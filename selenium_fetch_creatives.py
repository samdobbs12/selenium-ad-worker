#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Selenium creative fetcher for Meta Ad snapshot pages (API-free).
Targets MySQL table (default: adimagedb.ExternalAds), downloads main creative
image from each ad_snapshot_url, uploads to S3 (RAW + processed), and updates DB.

Sharding supported via --shard-idx / --shard-total, so you can run many EC2
instances in parallel without overlap.
"""

import os, time, argparse, json, random
from pathlib import Path
from io import BytesIO
from typing import Optional, List

import requests
import mysql.connector
import boto3
from dotenv import load_dotenv

# --- Selenium
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.common.exceptions import (
    InvalidSessionIdException, WebDriverException, TimeoutException
)
from webdriver_manager.chrome import ChromeDriverManager

# --- Imaging
from PIL import Image, ImageChops

# ------------ Env ------------
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH, override=True)

DB_HOST = os.getenv("DB_HOST")
DB_USER = os.getenv("DB_USER")
DB_PASS = os.getenv("DB_PASS")
DB_NAME = os.getenv("DB_NAME", "adimagedb")
TABLE_NAME = os.getenv("ADS_TABLE", "ExternalAds")  # <— default to ExternalAds

AWS_REGION = os.getenv("AWS_REGION", "eu-west-2")
S3_BUCKET  = os.getenv("S3_BUCKET")
S3_PREFIX  = os.getenv("S3_PREFIX", "facebook_ads")

ANALYSIS_MAX_SIDE = int(os.getenv("ANALYSIS_MAX_SIDE", "384"))
ANALYSIS_QUALITY  = int(os.getenv("ANALYSIS_QUALITY", "80"))

USER_AGENT = os.getenv("SCRAPER_UA", "fb-ad-snap-fetcher/2.0")

if not all([DB_HOST, DB_USER, DB_PASS, DB_NAME, AWS_REGION, S3_BUCKET]):
    raise RuntimeError("Missing env vars. Ensure .env has DB_*, AWS_REGION, S3_BUCKET.")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})

s3 = boto3.client("s3", region_name=AWS_REGION)

# ------------ DB helpers ------------
def get_db():
    return mysql.connector.connect(
        host=DB_HOST, user=DB_USER, password=DB_PASS, database=DB_NAME
    )

def fetch_targets(
    table: str,
    batch: int,
    processed_only: bool,
    shard_idx: int,
    shard_total: int,
    where_sql: Optional[str] = None,
) -> List[dict]:
    """
    Pull a batch of rows that still need images.
    Sharding: MOD(CAST(Ad_ID AS UNSIGNED), shard_total) = shard_idx
    """
    need_clause = (
        "processed_s3_link IS NULL OR processed_s3_link=''"
        if processed_only else "(s3_link IS NULL OR s3_link='')"
    )
    extra = f"AND ({where_sql})" if where_sql else ""
    sql = f"""
        SELECT Ad_ID, ad_snapshot_url, ad_reached_countries
        FROM {table}
        WHERE ({need_clause})
          AND ad_snapshot_url IS NOT NULL AND ad_snapshot_url <> ''
          AND MOD(CAST(Ad_ID AS UNSIGNED), %s) = %s
          {extra}
        ORDER BY Ad_ID DESC
        LIMIT %s
    """
    conn = get_db()
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(sql, (shard_total, shard_idx, batch))
        return cur.fetchall()
    finally:
        cur.close(); conn.close()

def update_links(table: str, ad_id: str, s3_link: str = None, processed_s3_link: str = None):
    sets, vals = [], []
    if s3_link is not None:
        sets.append("s3_link=%s"); vals.append(s3_link)
    if processed_s3_link is not None:
        sets.append("processed_s3_link=%s"); vals.append(processed_s3_link)
    if not sets: return
    vals.append(ad_id)
    sql = f"UPDATE {table} SET {', '.join(sets)} WHERE Ad_ID=%s"
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(sql, tuple(vals))
        conn.commit()
    finally:
        cur.close(); conn.close()

# ------------ Selenium + fetch ------------
def _new_driver(headless=True):
    opts = Options()
    if headless:
        # new headless mode is faster & less flaky
        opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--window-size=1280,2000")
    opts.add_argument(f"user-agent={USER_AGENT}")
    opts.page_load_strategy = "eager"

    # Use system Chrome if present; webdriver_manager grabs a matching chromedriver
    service = Service(ChromeDriverManager().install())
    d = webdriver.Chrome(service=service, options=opts)
    d.set_page_load_timeout(45)
    d.implicitly_wait(10)
    return d

def _best_img_sources(driver) -> List[str]:
    """
    Heuristics: prefer fbcdn/safe_image URLs, fall back to largest srcset.
    """
    sources = []
    imgs = driver.find_elements(By.TAG_NAME, "img")
    for img in imgs:
        src = img.get_attribute("src") or ""
        srcset = img.get_attribute("srcset") or ""
        alt = (img.get_attribute("alt") or "").strip()

        # score by host + missing alt (ads usually have generic/empty alt)
        score = 0
        if any(k in src for k in ("fbcdn.net", "safe_image.php", "fbcdn")):
            score += 10
        if not alt:
            score += 1

        if src:
            sources.append((score, src))

        # parse srcset for largest candidate
        if srcset:
            # format: url w  url2 w2 ...
            parts = [p.strip() for p in srcset.split(",")]
            for p in parts:
                url_only = p.split(" ")[0]
                if url_only:
                    sources.append((score + 0.5, url_only))

    sources.sort(reverse=True)  # highest score first
    # de-duplicate preserving order
    seen, ordered = set(), []
    for _, u in sources:
        if u not in seen:
            seen.add(u); ordered.append(u)
    return ordered

def fetch_image_bytes_selenium_with(driver, snapshot_url: str, debug=False) -> Optional[bytes]:
    if not snapshot_url:
        return None
    driver.get(snapshot_url)
    for src in _best_img_sources(driver):
        try:
            rr = SESSION.get(src, timeout=60, headers={"Referer": snapshot_url})
            ct = (rr.headers.get("Content-Type") or "").lower()
            if debug:
                print(f"    try src -> {rr.status_code} ct={ct} url={src[:80]}")
            if rr.ok and "image" in ct:
                return rr.content
        except Exception:
            continue
    if debug:
        print("    no matching image content-type")
    return None

# ------------ Imaging + S3 ------------
def _crop_whitespace(img: Image.Image) -> Image.Image:
    bg = Image.new(img.mode, img.size, img.getpixel((0, 0)))
    diff = ImageChops.difference(img, bg)
    bbox = diff.getbbox()
    return img.crop(bbox) if bbox else img

def make_analysis_jpeg(src_bytes: bytes, max_side: int, quality: int) -> bytes:
    im = Image.open(BytesIO(src_bytes)).convert("RGB")
    im = _crop_whitespace(im)
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        im = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()

def upload_jpeg(image_bytes: bytes, key: str) -> str:
    s3.put_object(Bucket=S3_BUCKET, Key=key, Body=image_bytes, ContentType="image/jpeg")
    return f"https://{S3_BUCKET}.s3.{AWS_REGION}.amazonaws.com/{key}"

def infer_country_folder(ad_reached_countries) -> str:
    """
    ad_reached_countries may be a JSON list or a comma-separated string.
    """
    if not ad_reached_countries:
        return "XX"
    if isinstance(ad_reached_countries, str):
        # try JSON first
        try:
            arr = json.loads(ad_reached_countries)
            if isinstance(arr, list) and arr:
                return (arr[0] or "XX")
        except Exception:
            # treat as "GB, IE" string
            parts = [p.strip() for p in ad_reached_countries.split(",") if p.strip()]
            return parts[0] if parts else "XX"
    if isinstance(ad_reached_countries, list) and ad_reached_countries:
        return (ad_reached_countries[0] or "XX")
    return "XX"

# ------------ Worker loop ------------
def run_worker(
    table: str,
    batch_size: int,
    processed_only: bool,
    shard_idx: int,
    shard_total: int,
    where: Optional[str],
    debug: bool,
    loop: bool,
    headless: bool,
):
    print(f"[START] table={table} processed_only={processed_only} shard={shard_idx}/{shard_total} batch={batch_size}")
    if where:
        print(f"[WHERE] {where}")
    driver = _new_driver(headless=headless)
    try:
        while True:
            rows = fetch_targets(table, batch=batch_size, processed_only=processed_only,
                                 shard_idx=shard_idx, shard_total=shard_total, where_sql=where)
            if not rows:
                print("[DONE] No more rows for this shard.")
                break

            for row in rows:
                ad_id = str(row["Ad_ID"])
                snapshot_url = row["ad_snapshot_url"]
                country = infer_country_folder(row.get("ad_reached_countries"))

                print(f"[FETCH] {ad_id}")
                img_bytes = None
                for attempt in range(2):
                    try:
                        img_bytes = fetch_image_bytes_selenium_with(driver, snapshot_url, debug=debug)
                        if img_bytes:
                            break
                    except (InvalidSessionIdException, WebDriverException, TimeoutException) as e:
                        print(f"[WARN] {ad_id} webdriver issue {e.__class__.__name__}; restarting")
                        try: driver.quit()
                        except Exception: pass
                        driver = _new_driver(headless=headless)
                        time.sleep(0.5)

                if not img_bytes:
                    print(f"[SKIP] {ad_id} no image bytes")
                    # tiny jitter to avoid herding
                    time.sleep(0.1 + random.random() * 0.2)
                    continue

                # Upload RAW
                raw_key = f"{S3_PREFIX}/{country}/{ad_id}.jpg"
                s3_link = upload_jpeg(img_bytes, raw_key)

                # Upload PROCESSED
                processed_link = None
                try:
                    small_jpg = make_analysis_jpeg(img_bytes, ANALYSIS_MAX_SIDE, ANALYSIS_QUALITY)
                    proc_key = f"{S3_PREFIX}/processed/{country}/{ad_id}.jpg"
                    processed_link = upload_jpeg(small_jpg, proc_key)
                except Exception as e:
                    print(f"[NOTE] {ad_id} resize failed: {e}")

                # Update DB
                update_links(table, ad_id, s3_link=s3_link, processed_s3_link=processed_link)
                print(f"[OK] {ad_id} raw={'SET' if s3_link else 'NULL'} processed={'SET' if processed_link else 'NULL'}")

                # polite pause between items
                time.sleep(0.05 + random.random() * 0.15)

            # brief pause between batches
            time.sleep(0.25)
            if not loop:
                break
    finally:
        try: driver.quit()
        except Exception: pass

def main():
    ap = argparse.ArgumentParser(description="Fetch creatives (images) for existing ads in MySQL")
    ap.add_argument("--table", default=TABLE_NAME, help="Table to read/update (default from .env ADS_TABLE or ExternalAds)")
    ap.add_argument("--batch-size", type=int, default=80, help="Rows per DB batch")
    ap.add_argument("--processed-only", action="store_true", help="Only fill processed_s3_link")
    ap.add_argument("--shard-idx", type=int, default=0, help="Shard index (0-based)")
    ap.add_argument("--shard-total", type=int, default=1, help="Shard total")
    ap.add_argument("--where", default=None, help='Extra SQL predicate, e.g. "ad_delivery_start_time >= \'2025-07-01\'"')
    ap.add_argument("--debug", action="store_true", help="Verbose image fetch logs")
    ap.add_argument("--one-pass", action="store_true", help="Run one batch and exit")
    ap.add_argument("--no-headless", action="store_true", help="Disable headless mode (debugging)")
    args = ap.parse_args()

    run_worker(
        table=args.table,
        batch_size=args.batch_size,
        processed_only=args.processed_only,
        shard_idx=args.shard_idx,
        shard_total=args.shard_total,
        where=args.where,
        debug=args.debug,
        loop=not args.one_pass,
        headless=not args.no_headless,
    )

if __name__ == "__main__":
    main()
