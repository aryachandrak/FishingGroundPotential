import os
import calendar
from datetime import datetime
from dateutil.relativedelta import relativedelta
import netrc
import requests

netrc_path = os.path.expanduser("~/.netrc")

auth = netrc.netrc(netrc_path)

username, account, password = auth.authenticators("urs.earthdata.nasa.gov")

# ==========================================================
# KONFIGURASI
# ==========================================================

BASE_URL = "https://oceandata.sci.gsfc.nasa.gov/cgi/getfile"

SST_FOLDER = os.path.join("data_mentah", "sst")
CHL_FOLDER = os.path.join("data_mentah", "chlor_a")

os.makedirs(SST_FOLDER, exist_ok=True)
os.makedirs(CHL_FOLDER, exist_ok=True)


# ==========================================================
# FUNGSI DOWNLOAD
# ==========================================================

def download_file(filename, folder):

    filepath = os.path.join(folder, filename)

    # Jika file sudah ada
    if os.path.exists(filepath):
        print(f"✓ File sudah ada : {filename}")
        return filepath

    url = f"{BASE_URL}/{filename}"

    print(f"Download : {filename}")

    try:

        response = requests.get(
            url,
            auth=(username, password),
            stream=True,
            timeout=60,
            allow_redirects=True
        )

        if response.status_code == 200:

            with open(filepath, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

            print("✓ Download berhasil")

            return filepath

        elif response.status_code == 404:

            print("✗ Data belum tersedia")

        else:

            print(f"✗ Error : {response.status_code}")

    except Exception as e:

        print(e)

    return None


# ==========================================================
# CEK DATA TERBARU (3 BULAN TERAKHIR)
# ==========================================================

def get_latest_dataset():

    today = datetime.today()

    for i in range(3):

        d = today - relativedelta(months=i)

        year = d.year
        month = d.month

        first = f"{year}{month:02d}01"

        last = f"{year}{month:02d}{calendar.monthrange(year, month)[1]:02d}"

        print("\n=======================================")
        print(f"Mencari data {year}-{month:02d}")
        print("=======================================")

        chl_filename = (
            f"AQUA_MODIS.{first}_{last}"
            f".L3m.MO.CHL.chlor_a.4km.NRT.nc"
        )

        sst_filename = (
            f"AQUA_MODIS.{first}_{last}"
            f".L3m.MO.SST4.sst4.4km.nc"
        )

        chl_path = download_file(chl_filename, CHL_FOLDER)

        sst_path = download_file(sst_filename, SST_FOLDER)

        # Jika keduanya tersedia
        if chl_path is not None and sst_path is not None:

            print("\n=======================================")
            print(f"Menggunakan data {year}-{month:02d}")
            print("=======================================\n")

            return {
                "year": year,
                "month": month,
                "chl": chl_path,
                "sst": sst_path
            }

    print("\nTidak ada data yang tersedia.")

    return None


# ==========================================================
# TEST
# ==========================================================

if __name__ == "__main__":

    dataset = get_latest_dataset()

    if dataset:

        print(dataset["chl"])
        print(dataset["sst"])