"""Generate the eight teaching datasets in datasets/ from fixed seeds.

Every file is synthetic and made by this script; no row comes from a real person, shop or
company. Run it with no argument to rewrite all files, or name the files to rewrite:

    python scripts/gen_datasets.py                 # all eight
    python scripts/gen_datasets.py telecom_churn   # one file
    python scripts/gen_datasets.py --check         # compare with the committed files

The same NumPy and pandas versions (requirements/base.txt) give the same bytes. Each
generator has its own seed, so changing one file never shifts another. datasets/README.md
describes each file: columns, how it is generated and what the lessons use it for.

History: the first versions of these files (commit 9d66853) were made by an earlier agent
session that did not keep its generator. product_reviews_vi.csv could be rebuilt exactly
(20 templates in a fixed cycle, shuffled with NumPy RandomState(42), as pandas
DataFrame.sample(frac=1, random_state=42) does). The seven numeric files could not be
traced to any seed, so they were replaced on 23/12/2026 by the generators below, which
keep the columns, row counts, missing values and the main relations of the old files.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets"

SEEDS = {
    "telecom_churn": 2611,
    "housing_prices": 2612,
    "retail_sales_daily": 2613,
    "sensor_telemetry": 2614,
    "customer_rfm": 2615,
    "medical_insurance": 2616,
    "stock_returns_daily": 2617,
    # Reviews: the shuffle of the original file, see make_product_reviews.
    "product_reviews_vi": 42,
}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _with_missing(rng: np.random.Generator, values: np.ndarray, count: int) -> np.ndarray:
    """Blank `count` cells chosen at random (missing completely at random)."""
    out = values.astype(float).copy()
    out[rng.choice(len(out), size=count, replace=False)] = np.nan
    return out


# --------------------------------------------------------------------------------------
# telecom_churn.csv: 800 subscribers of a made-up mobile operator, label churn (left or not)
# --------------------------------------------------------------------------------------
def make_telecom_churn() -> pd.DataFrame:
    rng = np.random.default_rng(SEEDS["telecom_churn"])
    n = 800
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.51, 0.27, 0.22])
    tenure = rng.integers(1, 72, size=n)
    fee = np.round(np.clip(rng.normal(280, 92, size=n), 90, 600), 1)
    usage = np.round(np.clip(rng.lognormal(3.45, 0.55, size=n), 2.0, 140.0), 1)
    ticket_rate = np.where(contract == "Month-to-month", 1.9, 0.85)
    tickets = np.minimum(rng.poisson(ticket_rate), 6)
    payment = rng.choice(["E-wallet", "Auto bank", "Bank transfer", "Cash"], size=n, p=[0.34, 0.30, 0.22, 0.14])
    vip = (rng.random(n) < 0.165).astype(int)
    # Churn follows a logistic model: contract length, support tickets, tenure and VIP status
    # matter; fee and usage barely do. These are the relations the lessons discuss.
    z = (
        -0.40
        - 1.15 * (contract == "One year")
        - 2.70 * (contract == "Two year")
        + 0.60 * tickets
        - 0.043 * tenure
        - 0.50 * vip
        - 0.40 * (payment == "E-wallet")
        + 0.17 * (payment == "Cash")
        - 0.10 * (payment == "Bank transfer")
        + 0.003 * fee
        - 0.005 * usage
    )
    churn = (rng.random(n) < _sigmoid(z)).astype(int)
    usage = _with_missing(rng, usage, 15)
    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_fee": fee,
            "usage_gb": usage,
            "support_tickets": tickets,
            "contract_type": contract,
            "payment_method": payment,
            "is_vip": vip,
            "churn": churn,
        }
    )


# --------------------------------------------------------------------------------------
# housing_prices.csv: 600 made-up homes in six districts, price in billion VND
# --------------------------------------------------------------------------------------
DISTRICTS = {
    # name: (share, mean distance to the centre in km, price shift in billion VND)
    "Thu Duc": (0.24, 11.5, -1.30),
    "Quan 7": (0.19, 6.8, -0.35),
    "Binh Thanh": (0.19, 4.2, 0.0),
    "Quan 3": (0.14, 2.4, 1.15),
    "Quan 1": (0.12, 1.5, 1.95),
    "Go Vap": (0.12, 8.2, -1.65),
}
CONDITIONS = {"Tot": (0.43, 0.55), "Moi": (0.29, 0.90), "Trung binh": (0.20, 0.20), "Can sua": (0.08, 0.0)}


def make_housing_prices() -> pd.DataFrame:
    rng = np.random.default_rng(SEEDS["housing_prices"])
    n = 600
    names = list(DISTRICTS)
    share = np.array([DISTRICTS[d][0] for d in names])
    district = rng.choice(names, size=n, p=share / share.sum())
    dist_mean = np.array([DISTRICTS[d][1] for d in district])
    distance = np.round(np.clip(dist_mean + rng.normal(0, 1.1, size=n), 0.4, 15.0), 2)
    area = np.round(np.clip(rng.lognormal(np.log(78), 0.30, size=n), 28.0, 180.0), 1)
    bedrooms = np.clip(np.round(area / 27 + rng.normal(0, 0.6, size=n)), 1, 6).astype(int)
    bathrooms = np.clip(bedrooms - rng.choice([0, 1, 2], size=n, p=[0.34, 0.60, 0.06]), 1, 5).astype(int)
    age = rng.integers(0, 30, size=n).astype(float)
    floor = rng.integers(1, 18, size=n)
    cond_names = list(CONDITIONS)
    cond_p = np.array([CONDITIONS[c][0] for c in cond_names])
    condition = rng.choice(cond_names, size=n, p=cond_p / cond_p.sum()).astype(object)
    # Six large homes: they sit far out on area and price but follow the same price rule,
    # which is what the outlier lessons show.
    big = rng.choice(np.where(np.isin(district, ["Quan 1", "Binh Thanh", "Thu Duc"]))[0], size=6, replace=False)
    area[big] = np.array([210.0, 220.0, 235.0, 245.0, 250.0, 260.0])
    bedrooms[big] = rng.integers(2, 4, size=6)
    bathrooms[big] = np.maximum(bedrooms[big] - 1, 1)

    price = (
        0.70
        + 0.0765 * area
        + 0.15 * bedrooms
        + 0.19 * bathrooms
        - 0.105 * distance
        - 0.032 * age
        + 0.018 * floor
        + np.array([DISTRICTS[d][2] for d in district])
        + np.array([CONDITIONS[c][1] for c in condition])
        + rng.normal(0, 0.5, size=n)
    )
    price = np.round(np.maximum(price, 1.5), 3)
    distance = _with_missing(rng, distance, 12)
    age = _with_missing(rng, age, 18)
    condition[rng.choice(n, size=10, replace=False)] = np.nan
    return pd.DataFrame(
        {
            "area_m2": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "distance_km": distance,
            "house_age": age,
            "floor": floor,
            "district": district,
            "condition": condition,
            "price_billion": price,
        }
    )


# --------------------------------------------------------------------------------------
# retail_sales_daily.csv: two years of daily sales of one made-up shop (million VND)
# --------------------------------------------------------------------------------------
HOLIDAYS = ["01-01", "01-02", "01-03", "04-30", "09-02", "11-11", "12-25"]
MONTH_TEMP = [24.3, 26.1, 28.8, 30.8, 32.1, 32.7, 31.7, 30.0, 27.4, 25.5, 24.4, 23.7]
WEEKDAY = [0.0, -0.6, -0.2, -0.4, 11.9, 22.9, 23.7]  # Monday ... Sunday


def make_retail_sales_daily() -> pd.DataFrame:
    rng = np.random.default_rng(SEEDS["retail_sales_daily"])
    dates = pd.date_range("2024-01-01", periods=730, freq="D")
    t = np.arange(len(dates))
    promo = (rng.random(len(dates)) < 0.136).astype(int)
    holiday = dates.strftime("%m-%d").isin(HOLIDAYS).astype(int)
    temp = np.round(np.array([MONTH_TEMP[m - 1] for m in dates.month]) + rng.normal(0, 1.7, size=len(dates)), 1)
    season = np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365.25)
    sales = (
        114.0
        + 0.056 * t
        + np.array([WEEKDAY[d] for d in dates.dayofweek])
        + 26.8 * promo
        + 35.5 * holiday
        + 0.14 * temp
        + 15.8 * season
        + rng.normal(0, 7.35, size=len(dates))
    )
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "sales": np.round(sales, 2),
            "promo": promo,
            "is_holiday": holiday,
            "temperature_c": temp,
        }
    )


# --------------------------------------------------------------------------------------
# sensor_telemetry.csv: 600 readings of one made-up machine, 4.5% labelled anomalies
# --------------------------------------------------------------------------------------
def make_sensor_telemetry() -> pd.DataFrame:
    rng = np.random.default_rng(SEEDS["sensor_telemetry"])
    n = 600
    temp = rng.normal(62.4, 3.05, size=n)
    vibration = 1.50 + 0.042 * (temp - 62.4) + rng.normal(0, 0.18, size=n)
    pressure = rng.normal(4.82, 0.25, size=n)
    current = 12.84 + 0.04 * (temp - 62.4) + 1.0 * (vibration - 1.50) + rng.normal(0, 0.55, size=n)
    anomaly = np.zeros(n, dtype=int)
    idx = np.sort(rng.choice(np.arange(3, n - 3), size=27, replace=False))
    anomaly[idx] = 1
    # Three kinds of fault, all with a high current: overheating, a vibration spike, a pressure drop.
    kind = rng.integers(0, 3, size=len(idx))
    for i, k in zip(idx, kind):
        if k == 0:
            temp[i] = rng.uniform(73, 87)
        elif k == 1:
            vibration[i] = rng.uniform(4.1, 5.7)
        else:
            pressure[i] = rng.uniform(2.35, 2.95)
        current[i] = rng.uniform(15.4, 18.9)
    return pd.DataFrame(
        {
            "timestamp_idx": np.arange(1, n + 1),
            "temp_c": np.round(temp, 2),
            "vibration_mm": np.round(vibration, 3),
            "pressure_bar": np.round(pressure, 3),
            "current_a": np.round(current, 2),
            "is_anomaly": anomaly,
        }
    )


# --------------------------------------------------------------------------------------
# customer_rfm.csv: 500 made-up shop customers, recency, frequency and money spent
# --------------------------------------------------------------------------------------
def make_customer_rfm() -> pd.DataFrame:
    rng = np.random.default_rng(SEEDS["customer_rfm"])
    n = 500
    channel = rng.choice(["App", "Web", "Store"], size=n, p=[0.48, 0.34, 0.18])
    # Log frequency, log recency and log basket size are drawn together: customers who buy
    # often came back recently and put a little less in each basket.
    mean = np.array([1.96, 3.67, 0.10])
    sd = np.array([0.95, 1.15, 0.60])
    corr = np.array([[1.0, -0.78, -0.31], [-0.78, 1.0, 0.03], [-0.31, 0.03, 1.0]])
    z = rng.multivariate_normal(mean, corr * np.outer(sd, sd), size=n)
    frequency = np.clip(np.round(np.exp(z[:, 0])), 1, 35).astype(int)
    recency = np.clip(np.round(np.exp(z[:, 1])), 1, 220).astype(int)
    basket = np.exp(z[:, 2] + 0.18 * (channel == "Web"))
    monetary = np.round(np.clip(frequency * basket, 0.4, 45.0), 2)
    return pd.DataFrame(
        {
            "customer_id": [f"KH{1001 + i}" for i in range(n)],
            "recency_days": recency,
            "frequency": frequency,
            "monetary_million": monetary,
            "avg_basket": np.round(monetary / frequency, 3),
            "channel": channel,
        }
    )


# --------------------------------------------------------------------------------------
# medical_insurance.csv: 500 made-up policy holders, yearly charges in million VND
# --------------------------------------------------------------------------------------
def make_medical_insurance() -> pd.DataFrame:
    rng = np.random.default_rng(SEEDS["medical_insurance"])
    n = 500
    age = rng.integers(18, 65, size=n)
    bmi = np.round(np.clip(rng.normal(24.3, 4.3, size=n), 16.0, 36.0), 1)
    children = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.36, 0.31, 0.22, 0.07, 0.04])
    smoker = rng.choice(["no", "yes"], size=n, p=[0.755, 0.245])
    region = rng.choice(["Nam", "Bac", "Trung"], size=n, p=[0.39, 0.31, 0.30])
    s = smoker == "yes"
    # Smoking adds a lot, and more so with a high BMI; above BMI 30 smokers pay a further jump.
    charges = (
        -1.6
        + 0.246 * age
        + 0.21 * bmi
        + 0.80 * children
        + s * (0.9 + 0.74 * bmi)
        + 5.8 * (s & (bmi > 30))
        + 0.5 * (region == "Nam")
        - 0.55 * (region == "Trung")
        + rng.normal(0, 2.35, size=n)
    )
    return pd.DataFrame(
        {
            "age": age,
            "bmi": bmi,
            "children": children,
            "smoker": smoker,
            "region": region,
            "charges_million": np.round(np.maximum(charges, 4.5), 2),
        }
    )


# --------------------------------------------------------------------------------------
# stock_returns_daily.csv: 800 trading days of one made-up share, with calm and volatile spells
# --------------------------------------------------------------------------------------
def make_stock_returns_daily() -> pd.DataFrame:
    rng = np.random.default_rng(SEEDS["stock_returns_daily"])
    n = 800
    dates = pd.bdate_range("2023-06-01", periods=n)
    regime = np.zeros(n, dtype=int)
    for i in range(1, n):
        stay = 0.97 if regime[i - 1] == 0 else 0.925
        regime[i] = regime[i - 1] if rng.random() < stay else 1 - regime[i - 1]
    z_calm = rng.standard_t(5, size=n) / np.sqrt(5 / 3)
    z_wild = rng.normal(0, 1, size=n)
    z = np.where(regime == 1, z_wild, z_calm)
    # Inside each spell, volatility also clusters: a GARCH(1,1) multiplier h with the usual textbook
    # values for daily share returns (alpha 0.10, beta 0.85) and long-run mean 1.
    alpha, beta = 0.10, 0.85
    h = np.ones(n)
    for i in range(1, n):
        h[i] = (1 - alpha - beta) + alpha * z[i - 1] ** 2 * h[i - 1] + beta * h[i - 1]
    mu = np.where(regime == 1, -0.39, 0.20)
    scale = np.where(regime == 1, 2.83, 1.68)
    ret = np.round(mu + scale * np.sqrt(h) * z, 4)
    # return_pct is a log return in percent, as in the original file and as ts-04 reads it:
    # close moves by exp(return_pct / 100) each day.
    close = np.round(100 * np.exp(np.cumsum(ret) / 100), 2)
    volume = np.round(np.exp(np.log(780_000) + 0.62 * regime + 0.08 * np.abs(ret) + rng.normal(0, 0.30, size=n))).astype(int)
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "close": close,
            "return_pct": ret,
            "volume": volume,
            "regime_vol": regime,
        }
    )


# --------------------------------------------------------------------------------------
# product_reviews_vi.csv: 300 short reviews in Vietnamese without diacritics
# --------------------------------------------------------------------------------------
# Twenty review templates written for this course, each with its category, sentiment and
# rating. Four of them come in three wordings that rotate every 20 rows.
REVIEW_TEMPLATES = [
    ([
        "Tai nghe tot qua, am thanh trong tre ro net, pin trau ca tuan",
        "Tai nghe tot qua, am thanh can bang ro net, pin dung lau",
        "Tai nghe tot qua, am thanh song dong ro net, pin on dinh",
    ], "electronics", 1, 5),
    ([
        "San pham kem chat luong, dung hai ngay da loi va nong may",
        "San pham de hong, dung hai ngay da loi va nong may",
        "San pham sai mo ta, dung hai ngay da loi va nong may",
    ], "electronics", 0, 1),
    ([
        "Giao hang dung hen, dong goi can than, san pham xuat sac",
        "Giao hang trong ngay, dong goi can than, san pham xuat sac",
        "Giao hang sieu nhanh, dong goi can than, san pham xuat sac",
    ], "delivery", 1, 5),
    (["Giao hang qua cham, hop bi mop meo va thieu phu kien"], "delivery", 0, 1),
    (["Ao vai ung y, mac mat, duong may chac chan dung size"], "fashion", 1, 5),
    (["Vai mong va nhan nhieu, khong giong anh quang cao"], "fashion", 0, 2),
    (["May xay ben dep, chay em va de ve sinh sau khi dung"], "home", 1, 4),
    (["May keu to bat thuong, mui nhua kho chiu khi moi bat"], "home", 0, 2),
    ([
        "Nhan vien tu van nhiet tinh, ho tro doi tra dung hen",
        "Nhan vien tu van nhiet tinh, ho tro doi tra trong ngay",
        "Nhan vien tu van nhiet tinh, ho tro doi tra sieu nhanh",
    ], "service", 1, 5),
    (["Nhan tin hoi bao hanh khong thay phan hoi, rat that vong"], "service", 0, 1),
    (["Chuot khong day bam nhay, ket noi on dinh va nhe tay"], "electronics", 1, 4),
    (["Pin tut nhanh, sac khong vao dien sau mot tuan su dung"], "electronics", 0, 1),
    (["Ban phim co go suong tay, den nen dep va chac chan"], "electronics", 1, 5),
    (["Dong goi so sai lam vo nap hop, can cai thien ngay"], "delivery", 0, 2),
    (["Noi chien khong dau lam nong nhanh, thuc an gion deu"], "home", 1, 4),
    (["Form giay bi chat, keo dan lem nhem va de cung"], "fashion", 0, 2),
    (["Giay di em chan, form dep, gia hop ly so voi chat luong"], "fashion", 1, 4),
    (["Dieu khien tu xa bi liet nut nguon, phai gui tra lai"], "home", 0, 1),
    (["Dong ho thong minh do nhip tim chuan, man hinh sang ro"], "electronics", 1, 4),
    (["Cham soc khach hang tra loi qua loa, xu ly khieu nai cham"], "service", 0, 2),
]


def make_product_reviews_vi() -> pd.DataFrame:
    rows = []
    for i in range(300):
        texts, category, sentiment, rating = REVIEW_TEMPLATES[i % 20]
        rows.append((f"REV{i + 1:03d}", texts[(i // 20) % len(texts)], category, sentiment, rating))
    df = pd.DataFrame(rows, columns=["review_id", "text", "category", "sentiment", "rating"])
    return df.sample(frac=1, random_state=SEEDS["product_reviews_vi"]).reset_index(drop=True)


MAKERS = {
    "telecom_churn": make_telecom_churn,
    "housing_prices": make_housing_prices,
    "retail_sales_daily": make_retail_sales_daily,
    "sensor_telemetry": make_sensor_telemetry,
    "customer_rfm": make_customer_rfm,
    "medical_insurance": make_medical_insurance,
    "stock_returns_daily": make_stock_returns_daily,
    "product_reviews_vi": make_product_reviews_vi,
}


def render(name: str) -> str:
    buf = io.StringIO()
    MAKERS[name]().to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", help=f"files to write, from: {', '.join(MAKERS)} (default: all)")
    ap.add_argument("--check", action="store_true", help="compare with datasets/ instead of writing")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (default: datasets/)")
    args = ap.parse_args(argv)
    unknown = [n for n in args.names if n not in MAKERS]
    if unknown:
        ap.error(f"unknown dataset: {', '.join(unknown)}")
    names = args.names or list(MAKERS)
    bad = 0
    for name in names:
        text = render(name)
        path = args.out / f"{name}.csv"
        if args.check:
            # Universal newlines: a Windows checkout with CRLF still compares equal.
            same = path.exists() and path.read_text(encoding="utf-8") == text
            print(f"{'OK  ' if same else 'DIFF'} {path.name}")
            bad += not same
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path.name}: {text.count(chr(10)) - 1} rows")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
