"""Generate a realistic synthetic public-grievance dataset for MIS & SLA analytics."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

DEPARTMENTS = {
    "Municipal Water & Sanitation": {
        "sla_hours": 72,
        "base_hours": 64,
        "weight": 0.17,
        "templates": [
            "Irregular drinking water supply and low pipeline pressure in ward",
            "Overflowing storm drain and waterlogging near main market road",
            "Contaminated tap water reported in residential block",
            "Blocked sewer line causing sanitation hazard for residents",
        ],
    },
    "Electricity & Power Distribution": {
        "sla_hours": 48,
        "base_hours": 36,
        "weight": 0.16,
        "templates": [
            "Frequent unscheduled power outage and voltage fluctuation",
            "Faulty distribution transformer sparking near school lane",
            "Incorrect electricity meter reading and inflated monthly bill",
            "Streetlight pole non-functional on highway junction",
        ],
    },
    "Land Records & Revenue": {
        "sla_hours": 168,
        "base_hours": 195,
        "weight": 0.13,
        "templates": [
            "Delay in land mutation certificate after online fee payment",
            "Mismatch in khatauni land record owner name correction pending",
            "Certified copy of property deed not issued within timeline",
            "Boundary demarcation request pending at tehsil revenue office",
        ],
    },
    "Public Health & Hospitals": {
        "sla_hours": 48,
        "base_hours": 44,
        "weight": 0.12,
        "templates": [
            "Shortage of essential medicines at district primary health centre",
            "Long waiting queue at outpatient registration counter",
            "Delayed diagnostic lab report on e-hospital portal",
            "Ambulance dispatch delay for emergency maternity call",
        ],
    },
    "Ration & Food Civil Supplies": {
        "sla_hours": 120,
        "base_hours": 112,
        "weight": 0.12,
        "templates": [
            "Biometric authentication failure at fair price ration shop",
            "Pending ration card member addition request on portal",
            "Underweight food grain distribution reported at depot",
            "Aadhaar seeding status not updated for PDS beneficiary",
        ],
    },
    "Transport & Road Infrastructure": {
        "sla_hours": 120,
        "base_hours": 134,
        "weight": 0.11,
        "templates": [
            "Deep potholes and damaged culvert on district connecting road",
            "Driving licence smart card dispatch delayed beyond deadline",
            "Pending vehicle RC transfer verification at RTO office",
            "Traffic signal malfunction at busy railway crossing",
        ],
    },
    "Digital Portal & e-District": {
        "sla_hours": 72,
        "base_hours": 52,
        "weight": 0.10,
        "templates": [
            "OTP failure and session timeout during income certificate upload",
            "Payment deducted on portal but acknowledgement receipt not generated",
            "Caste certificate digital signature verification error",
            "Unable to download domicile certificate PDF from e-district",
        ],
    },
    "Social Welfare & Pensions": {
        "sla_hours": 144,
        "base_hours": 152,
        "weight": 0.09,
        "templates": [
            "Old age pension DBT installment pending for two months",
            "Widow pension bank account IFSC update not reflected",
            "Scholarship verification stuck at district welfare desk",
            "Disability pension renewal application showing pending status",
        ],
    },
}

DISTRICTS = [
    "Kolkata", "Howrah", "Barddhaman", "Hooghly", "North 24 Parganas",
    "South 24 Parganas", "Nadia", "Murshidabad", "Darjeeling", "Siliguri",
    "Paschim Medinipur", "Purba Medinipur", "Bankura", "Birbhum", "Malda",
]

CHANNELS = ["Web Portal", "Mobile App", "CSC Centre", "Helpline 1905"]
CHANNEL_WEIGHTS = [0.42, 0.25, 0.21, 0.12]
CHANNEL_MULTIPLIER = {
    "Web Portal": 0.90,
    "Mobile App": 0.94,
    "CSC Centre": 1.24,
    "Helpline 1905": 1.10,
}

PRIORITIES = ["Low", "Medium", "High", "Critical"]
PRIORITY_WEIGHTS = [0.22, 0.45, 0.24, 0.09]
PRIORITY_MULTIPLIER = {"Low": 1.15, "Medium": 1.00, "High": 0.84, "Critical": 0.70}


def generate_raw_grievances(n_records: int = 12000, seed: int = 42) -> pd.DataFrame:
    """Create raw grievance tickets with realistic operational patterns and data dirtiness."""
    rng = np.random.default_rng(seed)

    dept_names = list(DEPARTMENTS.keys())
    dept_weights = np.array([DEPARTMENTS[d]["weight"] for d in dept_names])
    dept_weights = dept_weights / dept_weights.sum()

    start_ts = pd.Timestamp("2024-01-01")
    end_ts = pd.Timestamp("2025-12-31 23:00:00")
    total_hours = int((end_ts - start_ts).total_seconds() // 3600)

    # Seasonal weighting: monsoon (Jul-Sep) & year-end (Mar) see higher grievance volume
    raw_hours = rng.integers(0, total_hours, size=n_records)
    submitted_at = pd.to_datetime(start_ts) + pd.to_timedelta(raw_hours, unit="h")

    depts = rng.choice(dept_names, size=n_records, p=dept_weights)
    districts = rng.choice(DISTRICTS, size=n_records)
    channels = rng.choice(CHANNELS, size=n_records, p=CHANNEL_WEIGHTS)
    priorities = rng.choice(PRIORITIES, size=n_records, p=PRIORITY_WEIGHTS)

    rural_heavy = {"Bankura", "Birbhum", "Malda", "Murshidabad", "Paschim Medinipur"}

    ticket_ids = [f"GRV-2024-{100000 + i}" for i in range(n_records)]
    descriptions = []
    sla_targets = []
    res_hours = []
    escalated = []
    csat = []

    for i in range(n_records):
        dept = depts[i]
        meta = DEPARTMENTS[dept]
        channel = channels[i]
        prio = priorities[i]
        dist = districts[i]
        month = submitted_at[i].month

        sla_h = meta["sla_hours"]
        sla_targets.append(sla_h)

        # Monsoon impact on municipal/power/roads
        seasonal = 1.0
        if month in (7, 8, 9) and dept in (
            "Municipal Water & Sanitation",
            "Electricity & Power Distribution",
            "Transport & Road Infrastructure",
        ):
            seasonal = 1.22

        district_factor = 1.16 if dist in rural_heavy else 0.96
        mean_h = meta["base_hours"] * CHANNEL_MULTIPLIER[channel] * PRIORITY_MULTIPLIER[prio] * seasonal * district_factor

        # Log-normal resolution time for realistic right-skewed tail
        sigma = 0.42
        mu = np.log(max(mean_h, 4.0)) - 0.5 * sigma**2
        actual_h = float(np.clip(rng.lognormal(mu, sigma), 2.0, 480.0))
        actual_h = round(actual_h, 1)
        res_hours.append(actual_h)

        breach = actual_h > sla_h
        esc_prob = 0.42 if breach else 0.06
        if prio in ("High", "Critical"):
            esc_prob += 0.08
        is_esc = int(rng.random() < min(esc_prob, 0.85))
        escalated.append(is_esc)

        base_csat = 2.4 if breach else 4.2
        score = float(np.clip(rng.normal(base_csat - 0.25 * is_esc, 0.55), 1.0, 5.0))
        csat.append(round(score, 1))

        tmpl = rng.choice(meta["templates"])
        descriptions.append(f"{tmpl} ({dist})")

    df = pd.DataFrame(
        {
            "ticket_id": ticket_ids,
            "submitted_at": submitted_at.strftime("%Y-%m-%d %H:%M:%S"),
            "department": depts,
            "district": districts,
            "intake_channel": channels,
            "priority": priorities,
            "sla_target_hours": sla_targets,
            "resolution_hours": res_hours,
            "escalated": escalated,
            "satisfaction_score": csat,
            "complaint_text": descriptions,
        }
    )

    # Inject realistic raw data issues for the ETL cleaning stage to handle
    dirty = df.copy()
    dirty.loc[dirty.sample(frac=0.015, random_state=seed).index, "intake_channel"] = " web portal "
    dirty.loc[dirty.sample(frac=0.01, random_state=seed + 1).index, "priority"] = "high"
    dirty.loc[dirty.sample(frac=0.02, random_state=seed + 2).index, "satisfaction_score"] = np.nan
    dirty.loc[dirty.sample(frac=0.005, random_state=seed + 3).index, "resolution_hours"] = np.nan
    dups = dirty.sample(n=85, random_state=seed + 4)
    dirty = pd.concat([dirty, dups], ignore_index=True)

    return dirty


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = DATA_DIR / "grievances_raw.csv"
    df = generate_raw_grievances()
    df.to_csv(raw_path, index=False)
    print(f"Generated raw dataset: {raw_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
