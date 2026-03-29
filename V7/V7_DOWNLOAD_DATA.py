"""
================================================================================
V7 DATA DOWNLOAD - Run this BEFORE V7_NEXT_GEN.py
================================================================================

3 escalating download methods:
  1. requests with confirm=t (bypasses Google Drive virus scan)
  2. gdown fallback
  3. Interactive personal copy (makes copy in YOUR Drive with fresh quota)

================================================================================
"""

import os
import zipfile

DATA_DIR = "/content/data"
ZIP_PATH = "/content/cfd_data.zip"
METADATA_ID = "1cVm5_yXIjKiz7MjMbAiSXAJu7m6hGG1e"
CFD_DATA_ID = "1r0mLJyGvXPv2GVdQs0N3knMmVUTEGPfS"


def check_data_exists():
    """Check if data is already downloaded."""
    meta = os.path.exists(f"{DATA_DIR}/metadata.csv")
    cases_dir = f"{DATA_DIR}/cfd_cases/Pressure & velocity"
    cases = os.path.exists(cases_dir) and len(os.listdir(cases_dir)) > 10
    return meta and cases


def requests_download(file_id, output_path, desc="file"):
    """Method 1: requests with confirm=t bypass."""
    import requests
    print(f"  Method 1 (requests+confirm=t): {desc}...")
    url = f"https://drive.google.com/uc?export=download&id={file_id}&confirm=t"
    try:
        response = requests.get(url, stream=True)
        if response.status_code == 200:
            with open(output_path, 'wb') as f:
                total = 0
                for chunk in response.iter_content(chunk_size=32768):
                    f.write(chunk)
                    total += len(chunk)
            size = os.path.getsize(output_path)
            if size > 1000:
                print(f"  ✓ Downloaded ({size / 1e6:.1f} MB)")
                return True
            else:
                print(f"  ✗ File too small ({size} bytes) — likely error page")
        else:
            print(f"  ✗ HTTP {response.status_code}")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
    return False


def gdown_download(file_id, output_path, desc="file"):
    """Method 2: gdown."""
    try:
        import gdown
    except ImportError:
        os.system("pip install -q gdown")
        import gdown

    print(f"  Method 2 (gdown): {desc}...")
    try:
        gdown.download(id=file_id, output=output_path, quiet=False)
        if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
            print(f"  ✓ Downloaded via gdown")
            return True
    except Exception as e:
        print(f"  ✗ gdown failed: {e}")
    return False


def personal_copy_download():
    """Method 3: Guide user to make personal Drive copy."""
    print("\n" + "=" * 60)
    print("📋 MANUAL DOWNLOAD - Personal Copy Method")
    print("=" * 60)
    print("""
Both automatic download methods failed (likely Google Drive quota exhaustion).

Steps to fix:
1. Open this link in your browser:
   https://drive.google.com/file/d/1r0mLJyGvXPv2GVdQs0N3knMmVUTEGPfS/view

2. Click "Make a copy" (or right-click → Make a copy)
   - This creates a copy in YOUR Drive with its own fresh quota

3. Mount your Google Drive in Colab:
   from google.colab import drive
   drive.mount('/content/drive')

4. Find and copy the file:
   !find /content/drive/MyDrive -name "cfd_data*" -type f 2>/dev/null
   # Then copy to /content/data/

Alternatively, download the ZIP from your browser and drag it
into the Colab file browser under /content/.
    """)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    if check_data_exists():
        n = len(os.listdir(f"{DATA_DIR}/cfd_cases/Pressure & velocity"))
        print(f"✅ Data already exists! ({n} folders)")
        print("   You can now run V7_NEXT_GEN.py")
        return

    print("=" * 60)
    print("📥 DOWNLOADING CFD DATA")
    print("=" * 60)

    # Download metadata
    meta_path = f"{DATA_DIR}/metadata.csv"
    if not os.path.exists(meta_path):
        print("\n📄 Downloading metadata...")
        if not requests_download(METADATA_ID, meta_path, "metadata"):
            if not gdown_download(METADATA_ID, meta_path, "metadata"):
                print("❌ Cannot download metadata")
                personal_copy_download()
                return

    # Download CFD data
    print("\n📦 Downloading CFD data (large file)...")
    if not requests_download(CFD_DATA_ID, ZIP_PATH, "CFD data ZIP"):
        if not gdown_download(CFD_DATA_ID, ZIP_PATH, "CFD data ZIP"):
            print("❌ Both download methods failed")
            personal_copy_download()
            return

    # Extract
    print("\n📦 Extracting...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        z.extractall(DATA_DIR)
    print("✓ Extraction complete")

    # Clean up ZIP
    if os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)

    if check_data_exists():
        print("\n✅ Data ready! Now run V7_NEXT_GEN.py")
    else:
        print("\n❌ Something went wrong — data not fully extracted")


if __name__ == "__main__":
    main()
