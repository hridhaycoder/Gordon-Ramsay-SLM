import time
from bs4 import BeautifulSoup #type: ignore
from playwright.sync_api import sync_playwright #type: ignore

BASE_URL = "https://subslikescript.com"
SERIES_URL = f"{BASE_URL}/series/Kitchen_Nightmares-983514"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()

    print("Loading series page...")
    page.goto(SERIES_URL, timeout=60000)
    page.wait_for_selector("a[href*='/season-']", timeout=15000)

    soup = BeautifulSoup(page.content(), "html.parser")
    episode_links = list(dict.fromkeys([
        BASE_URL + a["href"]
        for a in soup.find_all("a", href=True)
        if "/series/Kitchen_Nightmares-983514/season-" in a["href"]
    ]))
    print(f"Found {len(episode_links)} episodes! Downloading...")

    with open("input.txt", "w", encoding="utf-8") as f:
        for i, url in enumerate(episode_links):
            try:
                page.goto(url, timeout=60000)
                page.wait_for_selector("div.full-script", timeout=10000)

                ep_soup = BeautifulSoup(page.content(), "html.parser")
                script_box = ep_soup.find("div", class_="full-script")

                if script_box:
                    text = script_box.get_text(separator="\n", strip=True)
                    f.write(text + "\n\n")
                    print(f"[{i+1}/{len(episode_links)}] Saved: {url.split('/')[-1]}")

                time.sleep(1.5)
            except Exception as e:
                print(f"Skipped {url}: {e}")

    browser.close()

print("Finished! Check input.txt")
