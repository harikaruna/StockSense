import os
import time
from playwright.sync_api import sync_playwright

APP_URL = os.environ.get("STREAMLIT_APP_URL")

def wake_app():
    if not APP_URL:
        raise ValueError("STREAMLIT_APP_URL environment variable is missing.")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        
        print(f"Visiting {APP_URL}...")
        page.goto(APP_URL, timeout=60000)
        
        # Wait for the page to settle and establish a WebSocket connection
        page.wait_for_timeout(10000)
        
        # Check if the sleep button is present and click it
        wake_button = page.get_by_role("button", name="Yes, get this app back up!")
        if wake_button.is_visible():
            print("App is asleep. Clicking wake-up button...")
            wake_button.click()
            # Wait for the app to spin back up
            page.wait_for_timeout(30000)
            print("Wake-up triggered successfully.")
        else:
            print("App is already awake and active.")
            
        browser.close()

if __name__ == "__main__":
    wake_app()
