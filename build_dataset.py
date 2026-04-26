"""
Generates 200 synthetic medical conference sessions and stores them in SQLite.

Mimics what the Connected Insight team faces: a conference attendee gets
thousands of session abstracts and must figure out which ones are relevant.

Sessions span a realistic mix of therapeutic areas with emphasis on
rare diseases (Alexion-relevant) and oncology, since both are high-volume
in medical conferences and resemble Day Nine's actual data.
"""

import sqlite3
import random
import os
from pathlib import Path

random.seed(42)  # reproducibility

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "sessions.db"

# --- Building blocks for synthetic abstracts ------------------------------

TRACKS = [
    "Rare Diseases",
    "Oncology",
    "Cardiology",
    "Neurology",
    "Immunology",
    "Hematology",
    "Nephrology",
    "Endocrinology",
]

SESSION_TYPES = [
    "Oral Presentation",
    "Poster Discussion",
    "Symposium",
    "Late-Breaking Abstract",
    "Educational Session",
    "Plenary",
]

# Weighted phase pool: Phase 2 and Phase 3 dominate, as they do in real conferences.
# Using a list with repetitions is the cheapest way to weight random.choice without numpy.
PHASES = (
    ["Phase 3"] * 8
    + ["Phase 2"] * 6
    + ["Phase 1"] * 2
    + ["Phase 4"] * 2
    + ["Preclinical"] * 1
    + ["Real-World Evidence"] * 3
)

DAYS = ["Day 1", "Day 2", "Day 3"]

# Pools of realistic content per track. Each pool has (title_template, abstract_template)
# Variables in abstracts get filled in with random clinical concepts.
TEMPLATES = {
    "Rare Diseases": [
        (
            "Long-term efficacy of {drug} in {disease}",
            "We report 24-month follow-up data for {n_patients} patients with {disease} "
            "treated with {drug}, a {moa}. The primary endpoint was {endpoint}. "
            "Results show a {effect_size} reduction in {biomarker}, with {safety} safety profile. "
            "These findings support {drug} as a long-term treatment option for {disease}, "
            "particularly in patients with {subgroup}."
        ),
        (
            "Complement inhibition in {disease}: real-world outcomes",
            "This {study_type} analysis evaluated {n_patients} patients with {disease} "
            "receiving {drug}. We assessed hemoglobin stabilization, transfusion independence, "
            "and breakthrough hemolysis events. {percent}% of patients achieved transfusion "
            "independence by month 6. {biomarker} normalized in {percent2}% of cases."
        ),
        (
            "Genetic landscape of {disease} in pediatric populations",
            "We sequenced {n_patients} pediatric patients with suspected {disease}. "
            "Pathogenic variants were identified in {percent}% of cases. The most frequent "
            "gene was {gene}. Implications for early diagnosis and treatment with "
            "{drug_class} are discussed."
        ),
    ],
    "Oncology": [
        (
            "{drug} versus standard chemotherapy in {cancer}: {phase} trial results",
            "In this {phase} randomized trial, {n_patients} patients with {cancer} were "
            "randomized to receive {drug} or standard chemotherapy. Median overall survival "
            "was {os_months} months versus {os_control} months (HR {hr}, p<0.001). "
            "Grade 3+ adverse events occurred in {percent}% of the treatment arm."
        ),
        (
            "Tumor microenvironment biomarkers predict response to {drug} in {cancer}",
            "We analyzed tumor biopsies from {n_patients} patients treated with {drug} "
            "for {cancer}. {biomarker} expression correlated with progression-free survival. "
            "Patients with high {biomarker} had a {hr_inv}-fold improvement in PFS. "
            "These results may guide patient selection for {drug} therapy."
        ),
        (
            "Pediatric low-grade glioma: {phase} study of {drug}",
            "This open-label {phase} study enrolled {n_patients} pediatric patients with "
            "BRAF-altered low-grade glioma. {drug}, a {moa}, was administered orally. "
            "Objective response rate was {percent}%. Toxicity was manageable, with {ae} "
            "being the most common adverse event."
        ),
    ],
    "Cardiology": [
        (
            "{drug} in heart failure with preserved ejection fraction: {phase} results",
            "We randomized {n_patients} HFpEF patients to {drug} or placebo. The primary "
            "composite endpoint of cardiovascular death or HF hospitalization was reduced "
            "by {percent}% (HR {hr}, p<0.001). Quality of life scores improved significantly."
        ),
        (
            "Long-term outcomes after TAVR in low-risk patients",
            "We followed {n_patients} low-risk aortic stenosis patients post-TAVR for 5 years. "
            "All-cause mortality was {percent}%. Stroke rate was {percent2}%. "
            "Valve durability remained excellent with no significant gradient increase."
        ),
    ],
    "Neurology": [
        (
            "Disease-modifying therapy in early Alzheimer's: {drug} {phase} update",
            "{n_patients} participants with early symptomatic Alzheimer's received {drug}, "
            "an anti-amyloid monoclonal antibody. CDR-SB declined {percent}% slower in the "
            "treatment group. ARIA-E occurred in {percent2}% of treated participants."
        ),
        (
            "Gene therapy for spinal muscular atrophy: 5-year follow-up",
            "Long-term safety and efficacy data from {n_patients} SMA type 1 patients "
            "treated with onasemnogene abeparvovec. Motor milestone achievement was sustained "
            "in {percent}% of patients. No new safety signals emerged."
        ),
    ],
    "Immunology": [
        (
            "Janus kinase inhibition in {disease}: pooled safety analysis",
            "Pooled data from {n_patients} {disease} patients across {n_studies} clinical "
            "trials. Serious infections occurred in {percent}% per year. Cardiovascular events "
            "were balanced between treatment arms. Thromboembolic events warrant continued monitoring."
        ),
        (
            "Bispecific antibody {drug} in autoimmune {disease}",
            "{phase} study of {drug} in {n_patients} patients with refractory {disease}. "
            "Clinical remission was achieved in {percent}% by week 24. Cytokine release was mild "
            "in most patients. {drug} represents a novel mechanism for {disease}."
        ),
    ],
    "Hematology": [
        (
            "Eculizumab and ravulizumab in PNH: comparative real-world effectiveness",
            "Retrospective cohort of {n_patients} PNH patients across {n_centers} centers. "
            "We compared transfusion independence, hemoglobin trajectories, and breakthrough "
            "hemolysis between treatments. Switching from eculizumab to ravulizumab was associated "
            "with reduced infusion burden and stable LDH control."
        ),
        (
            "CAR-T therapy in {cancer}: long-term remission data",
            "{n_patients} patients with relapsed/refractory {cancer} received CAR-T cell therapy. "
            "Complete response rate was {percent}%. At 3 years, {percent2}% remained in remission. "
            "Cytokine release syndrome occurred in {percent3}% of patients, mostly grade 1-2."
        ),
    ],
    "Nephrology": [
        (
            "C5 inhibition in atypical hemolytic uremic syndrome: 10-year experience",
            "We report long-term outcomes from {n_patients} aHUS patients on chronic C5 inhibition. "
            "Renal function was preserved or improved in {percent}% of patients. Discontinuation "
            "attempts led to disease relapse in {percent2}% of cases, supporting indefinite therapy."
        ),
        (
            "Complement-mediated nephropathies: emerging therapeutic targets",
            "Review of complement biology in C3 glomerulopathy, IgA nephropathy, and "
            "membranous nephropathy. We discuss {drug} and other agents targeting the alternative "
            "pathway. {n_studies} ongoing trials are summarized with mechanism, endpoints, and timelines."
        ),
        (
            "Kidney transplantation in {disease}: outcomes and recurrence",
            "Retrospective analysis of {n_patients} kidney transplants in {disease} recipients. "
            "Graft survival at 5 years was {percent}%. Disease recurrence affected {percent2}% of grafts. "
            "Pre-transplant complement inhibition reduced recurrence risk significantly."
        ),
    ],
    "Endocrinology": [
        (
            "Once-weekly GLP-1 agonist in obesity: {phase} results",
            "{n_patients} adults with BMI ≥30 were randomized to {drug} or placebo. "
            "Mean weight loss was {percent}% versus {percent2}% (p<0.001). "
            "Gastrointestinal events were the most common adverse events but mostly transient."
        ),
        (
            "Continuous glucose monitoring impact in type 1 diabetes",
            "Multicenter study of {n_patients} type 1 diabetes patients using CGM systems. "
            "Time in range improved by {percent}%. Severe hypoglycemia events decreased by "
            "{percent2}%. Patient-reported quality of life metrics improved significantly."
        ),
    ],
}

# Drugs and concepts to fill into templates
DRUGS = [
    "ravulizumab", "eculizumab", "pegcetacoplan", "iptacopan", "danicopan",
    "tovorafenib", "selpercatinib", "trastuzumab deruxtecan", "ipilimumab", "nivolumab",
    "semaglutide", "tirzepatide", "lecanemab", "donanemab", "risdiplam",
    "upadacitinib", "tofacitinib", "rituximab", "obinutuzumab", "venetoclax",
    "empagliflozin", "dapagliflozin", "sacubitril/valsartan",
]

DISEASES = [
    "paroxysmal nocturnal hemoglobinuria",
    "atypical hemolytic uremic syndrome",
    "myasthenia gravis",
    "neuromyelitis optica spectrum disorder",
    "C3 glomerulopathy",
    "IgA nephropathy",
    "complement-mediated thrombotic microangiopathy",
    "generalized myasthenia gravis",
]

CANCERS = [
    "metastatic non-small cell lung cancer",
    "HER2-positive breast cancer",
    "relapsed multiple myeloma",
    "diffuse large B-cell lymphoma",
    "pediatric low-grade glioma",
    "metastatic colorectal cancer",
    "advanced melanoma",
    "acute lymphoblastic leukemia",
]

MOAS = [
    "C5 complement inhibitor",
    "factor B inhibitor",
    "BRAF inhibitor",
    "ADC targeting HER2",
    "anti-PD-1 monoclonal antibody",
    "GLP-1 receptor agonist",
    "anti-amyloid antibody",
    "JAK1 selective inhibitor",
    "BCL-2 inhibitor",
    "SGLT2 inhibitor",
]

BIOMARKERS = ["LDH", "C3 deposits", "PD-L1", "amyloid PET SUVR", "HbA1c", "NT-proBNP"]
GENES = ["CFH", "CFI", "MCP", "C3", "BRAF", "EGFR", "BRCA1/2", "SMN1"]
ENDPOINTS = [
    "transfusion independence",
    "progression-free survival",
    "change in eGFR slope",
    "MG-ADL score",
    "ARR reduction",
    "weight reduction at 68 weeks",
]

DRUG_CLASSES = [
    "complement inhibitors",
    "targeted kinase inhibitors",
    "monoclonal antibodies",
    "gene therapies",
    "immune modulators",
]

ADVERSE_EVENTS = ["headache", "infusion reactions", "infections", "fatigue", "rash"]
SAFETY = ["favorable", "manageable", "consistent with prior data", "acceptable"]
STUDY_TYPES = ["retrospective", "observational", "prospective real-world"]
SUBGROUPS = [
    "high disease activity",
    "prior treatment failure",
    "biomarker-positive disease",
    "early-onset disease",
]


def fill(template: str) -> str:
    """Fill placeholders in a template with random realistic values."""
    return template.format(
        drug=random.choice(DRUGS),
        disease=random.choice(DISEASES),
        cancer=random.choice(CANCERS),
        moa=random.choice(MOAS),
        biomarker=random.choice(BIOMARKERS),
        gene=random.choice(GENES),
        endpoint=random.choice(ENDPOINTS),
        drug_class=random.choice(DRUG_CLASSES),
        ae=random.choice(ADVERSE_EVENTS),
        safety=random.choice(SAFETY),
        study_type=random.choice(STUDY_TYPES),
        subgroup=random.choice(SUBGROUPS),
        n_patients=random.choice([42, 87, 124, 256, 312, 489, 612, 1024, 1432]),
        n_studies=random.choice([3, 4, 5, 6, 8]),
        n_centers=random.choice([8, 12, 18, 24]),
        percent=random.randint(35, 92),
        percent2=random.randint(20, 88),
        percent3=random.randint(10, 60),
        os_months=round(random.uniform(14, 38), 1),
        os_control=round(random.uniform(8, 18), 1),
        hr=round(random.uniform(0.45, 0.78), 2),
        hr_inv=round(random.uniform(2.1, 4.5), 1),
        effect_size=random.choice(["significant", "marked", "sustained", "clinically meaningful"]),
        phase=random.choice(["Phase 2", "Phase 3"]),
        ARIA="ARIA-E",
    )


def make_session(session_id: int) -> dict:
    """Build one synthetic session with title, abstract, and metadata."""
    track = random.choice(TRACKS)
    title_tpl, abstract_tpl = random.choice(TEMPLATES[track])
    title = fill(title_tpl)
    abstract = fill(abstract_tpl)

    return {
        "session_id": f"SES-{session_id:04d}",
        "title": title,
        "abstract": abstract,
        "track": track,
        "session_type": random.choice(SESSION_TYPES),
        "phase": random.choice(PHASES) if track in ["Oncology", "Rare Diseases", "Cardiology", "Immunology"] else "N/A",
        "day": random.choice(DAYS),
        "duration_min": random.choice([15, 20, 30, 45, 60]),
        "speakers": random.choice([
            "Dr. M. Chen, Prof. R. Williams",
            "Prof. A. Lopez",
            "Dr. K. Nakamura, Dr. F. Costa",
            "Prof. S. Bauer",
            "Dr. J. Patel, Dr. L. Andersson, Dr. P. Müller",
        ]),
    }


def build():
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            abstract TEXT NOT NULL,
            track TEXT NOT NULL,
            session_type TEXT NOT NULL,
            phase TEXT,
            day TEXT NOT NULL,
            duration_min INTEGER NOT NULL,
            speakers TEXT
        )
    """)

    sessions = [make_session(i) for i in range(1, 201)]

    cur.executemany("""
        INSERT INTO sessions
        (session_id, title, abstract, track, session_type, phase, day, duration_min, speakers)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, [
        (s["session_id"], s["title"], s["abstract"], s["track"], s["session_type"],
         s["phase"], s["day"], s["duration_min"], s["speakers"])
        for s in sessions
    ])
    conn.commit()
    conn.close()

    print(f"Generated 200 sessions in {DB_PATH}")
    print(f"\nSample session:\n  {sessions[0]['title']}")
    print(f"  Track: {sessions[0]['track']}, {sessions[0]['day']}, {sessions[0]['session_type']}")
    print(f"  Abstract: {sessions[0]['abstract'][:200]}...")


if __name__ == "__main__":
    build()
