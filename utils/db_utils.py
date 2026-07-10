# utils/db_utils.py
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "medi_friend.db"

DEFAULT_DOCTORS = [
    {"name": "Sarah Jenkins", "specialty": "Endocrinologist", "hospital": "City Central Health"},
    {"name": "Robert Chen", "specialty": "Cardiologist", "hospital": "St. Jude Heart Center"},
    {"name": "Elena Rostova", "specialty": "General Practitioner", "hospital": "Metro Family Clinic"},
    {"name": "Marcus Vance", "specialty": "Neurologist", "hospital": "Neurological Institute of Health"},
    {"name": "Amina Al-Jamil", "specialty": "Gastroenterologist", "hospital": "Valley Digestive Disease Center"},
    {"name": "Linus Sterling", "specialty": "Dermatologist", "hospital": "ClearSkin Dermatology Clinic"},
    {"name": "Vikram Mehta", "specialty": "General Practitioner", "hospital": "Metro Family Clinic"},
    {"name": "Chloe Beaufort", "specialty": "Emergency Physician", "hospital": "County General Hospital ER"},
    {"name": "Jonathan Vance", "specialty": "Orthopedic Surgeon", "hospital": "Bone & Joint Specialty Hospital"},
    {"name": "Siddharth Nair", "specialty": "Pediatrician", "hospital": "Starlight Children's Clinic"},
    {"name": "Naomi Kwong", "specialty": "Psychiatrist", "hospital": "Mind & Body Wellness Center"},
    {"name": "Carlos Mendez", "specialty": "Pulmonologist", "hospital": "Thoracic & Respiratory Institute"},
    {"name": "Arthur Pendelton", "specialty": "Oncologist", "hospital": "City Hope Cancer Care"},
    {"name": "Fatima Zahra", "specialty": "Ophthalmologist", "hospital": "Clear Sight Eye Pavilion"},
    {"name": "Oliver Vance", "specialty": "General Practitioner", "hospital": "Downtown Medical Alliance"},
]

DEFAULT_PATIENTS = {
    "P1001": {
        "patient_name": "John Doe",
        "previous_diseases": ["Diabetes", "Hypertension"],
        "allergies": ["Penicillin"],
        "current_medications": ["Metformin", "Lisinopril"],
        "family_history": ["Type 2 Diabetes"],
    },
    "P1002": {
        "patient_name": "Jane Smith",
        "previous_diseases": ["Asthma", "Allergic Rhinitis"],
        "allergies": ["Sulfa Drugs", "Peanuts"],
        "current_medications": ["Albuterol Inhaler"],
        "family_history": ["Asthma"],
    },
    "P1003": {
        "patient_name": "Michael Chang",
        "previous_diseases": ["Gastroesophageal Reflux Disease (GERD)"],
        "allergies": ["None reported"],
        "current_medications": ["Omeprazole"],
        "family_history": ["Hypertension"],
    },
    "P1004": {
        "patient_name": "Elena Rostova",
        "previous_diseases": ["Hypothyroidism"],
        "allergies": ["Aspirin"],
        "current_medications": ["Levothyroxine"],
        "family_history": ["Thyroid Cancer"],
    },
    "P1005": {
        "patient_name": "David Miller",
        "previous_diseases": ["Chronic Kidney Disease (Stage 2)", "Gout"],
        "allergies": ["Allopurinol"],
        "current_medications": ["Febuxostat", "Losartan"],
        "family_history": ["Polycystic Kidney Disease"],
    },
    "P1006": {
        "patient_name": "Sophia Martinez",
        "previous_diseases": ["Migraine with Aura", "Generalized Anxiety Disorder"],
        "allergies": ["NSAIDs"],
        "current_medications": ["Sumatriptan", "Sertraline"],
        "family_history": ["Depression", "Migraines"],
    },
    "P1007": {
        "patient_name": "Lahiru Januka",
        "previous_diseases": ["Hyperlipidemia"],
        "allergies": ["None reported"],
        "current_medications": ["Atorvastatin"],
        "family_history": ["Coronary Artery Disease"],
    },
    "PID-FBA34D": {
        "patient_name": "Unknown Name",
        "clinical_notes": "New patient registered via AI triage system.",
    },
    "200418800975": {
        "patient_name": "Selith Rubasingha",
        "clinical_notes": "New patient registered via AI triage system.",
    },
}


def _connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def _json_list(value: Any) -> str:
    if value is None:
        return json.dumps([])
    if isinstance(value, str):
        return value
    return json.dumps(list(value), ensure_ascii=False)


def _parse_json_list(value: Any) -> list:
    if value in (None, "", "null"):
        return []
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, list) else []
    except (TypeError, json.JSONDecodeError):
        return []


def _row_to_dict(row: sqlite3.Row | None) -> dict:
    if row is None:
        return {}
    data = dict(row)
    for field in ["previous_diseases", "allergies", "current_medications", "family_history", "suspected_conditions"]:
        if field in data:
            data[field] = _parse_json_list(data[field])
    return data


def initialize_database() -> None:
    with _connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS doctors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                specialty TEXT NOT NULL,
                hospital TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            DELETE FROM doctors
            WHERE rowid NOT IN (
                SELECT MIN(rowid)
                FROM doctors
                GROUP BY name, specialty, hospital
            )
            """
        )
        connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_doctors_unique ON doctors(name, specialty, hospital)"
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS patients (
                patient_id TEXT PRIMARY KEY,
                patient_name TEXT NOT NULL,
                previous_diseases TEXT NOT NULL DEFAULT '[]',
                allergies TEXT NOT NULL DEFAULT '[]',
                current_medications TEXT NOT NULL DEFAULT '[]',
                family_history TEXT NOT NULL DEFAULT '[]',
                clinical_notes TEXT NOT NULL DEFAULT '',
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS bookings (
                patient_id TEXT PRIMARY KEY,
                patient_name TEXT NOT NULL,
                suspected_conditions TEXT NOT NULL DEFAULT '[]',
                risk_level TEXT NOT NULL DEFAULT '',
                risk_explanation TEXT NOT NULL DEFAULT '',
                recommended_specialty TEXT NOT NULL DEFAULT '',
                appointment_doctor_name TEXT NOT NULL DEFAULT '',
                appointment_hospital TEXT NOT NULL DEFAULT '',
                appointment_date TEXT NOT NULL DEFAULT '',
                appointment_time TEXT NOT NULL DEFAULT '',
                booking_status TEXT NOT NULL DEFAULT '',
                previous_diseases TEXT NOT NULL DEFAULT '[]',
                allergies TEXT NOT NULL DEFAULT '[]',
                current_medications TEXT NOT NULL DEFAULT '[]',
                family_history TEXT NOT NULL DEFAULT '[]',
                clinical_summary TEXT NOT NULL DEFAULT '',
                generated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        doctor_count = connection.execute("SELECT COUNT(*) AS count FROM doctors").fetchone()["count"]
        if doctor_count == 0:
            connection.executemany(
                "INSERT OR IGNORE INTO doctors (name, specialty, hospital) VALUES (?, ?, ?)",
                [(doctor["name"], doctor["specialty"], doctor["hospital"]) for doctor in DEFAULT_DOCTORS],
            )

        patient_count = connection.execute("SELECT COUNT(*) AS count FROM patients").fetchone()["count"]
        if patient_count == 0:
            seed_rows = []
            for patient_id, payload in DEFAULT_PATIENTS.items():
                seed_rows.append(
                    (
                        patient_id,
                        payload.get("patient_name") or payload.get("name") or "Unknown",
                        _json_list(payload.get("previous_diseases")),
                        _json_list(payload.get("allergies")),
                        _json_list(payload.get("current_medications")),
                        _json_list(payload.get("family_history")),
                        payload.get("clinical_notes", ""),
                    )
                )
            connection.executemany(
                """
                INSERT OR REPLACE INTO patients
                (patient_id, patient_name, previous_diseases, allergies, current_medications, family_history, clinical_notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                seed_rows,
            )


def get_patient_by_id(patient_id: str) -> dict:
    initialize_database()
    with _connect() as connection:
        row = connection.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()
    return _row_to_dict(row)


def upsert_patient_record(
    patient_id: str,
    patient_name: str,
    previous_diseases: Iterable[str] | None = None,
    allergies: Iterable[str] | None = None,
    current_medications: Iterable[str] | None = None,
    family_history: Iterable[str] | None = None,
    clinical_notes: str = "",
) -> None:
    initialize_database()
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO patients (
                patient_id, patient_name, previous_diseases, allergies, current_medications, family_history, clinical_notes, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(patient_id) DO UPDATE SET
                patient_name=excluded.patient_name,
                previous_diseases=excluded.previous_diseases,
                allergies=excluded.allergies,
                current_medications=excluded.current_medications,
                family_history=excluded.family_history,
                clinical_notes=excluded.clinical_notes,
                updated_at=CURRENT_TIMESTAMP
            """,
            (
                patient_id,
                patient_name,
                _json_list(previous_diseases),
                _json_list(allergies),
                _json_list(current_medications),
                _json_list(family_history),
                clinical_notes,
            ),
        )


def get_all_doctors() -> list[dict]:
    initialize_database()
    with _connect() as connection:
        rows = connection.execute(
            "SELECT DISTINCT name, specialty, hospital FROM doctors ORDER BY specialty, name"
        ).fetchall()
    return [dict(row) for row in rows]


def get_doctors_by_specialty(specialty: str) -> list:
    initialize_database()
    with _connect() as connection:
        rows = connection.execute(
            "SELECT DISTINCT name, specialty, hospital FROM doctors WHERE LOWER(specialty) = LOWER(?) ORDER BY name",
            (specialty,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_all_specialties() -> list[str]:
    initialize_database()
    with _connect() as connection:
        rows = connection.execute("SELECT DISTINCT specialty FROM doctors ORDER BY specialty").fetchall()
    return [row["specialty"] for row in rows]


def upsert_booking_record(record: dict) -> None:
    initialize_database()
    appointment = record.get("appointment") or {}
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO bookings (
                patient_id, patient_name, suspected_conditions, risk_level, risk_explanation,
                recommended_specialty, appointment_doctor_name, appointment_hospital,
                appointment_date, appointment_time, booking_status,
                previous_diseases, allergies, current_medications, family_history,
                clinical_summary, generated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(patient_id) DO UPDATE SET
                patient_name=excluded.patient_name,
                suspected_conditions=excluded.suspected_conditions,
                risk_level=excluded.risk_level,
                risk_explanation=excluded.risk_explanation,
                recommended_specialty=excluded.recommended_specialty,
                appointment_doctor_name=excluded.appointment_doctor_name,
                appointment_hospital=excluded.appointment_hospital,
                appointment_date=excluded.appointment_date,
                appointment_time=excluded.appointment_time,
                booking_status=excluded.booking_status,
                previous_diseases=excluded.previous_diseases,
                allergies=excluded.allergies,
                current_medications=excluded.current_medications,
                family_history=excluded.family_history,
                clinical_summary=excluded.clinical_summary,
                generated_at=CURRENT_TIMESTAMP
            """,
            (
                record.get("patient_id", ""),
                record.get("patient_name", "Unknown"),
                _json_list(record.get("suspected_conditions")),
                record.get("risk_level", ""),
                record.get("risk_explanation", ""),
                record.get("recommended_specialty", ""),
                appointment.get("doctor_name", ""),
                appointment.get("hospital", ""),
                appointment.get("date", ""),
                appointment.get("time", ""),
                record.get("booking_status", ""),
                _json_list(record.get("previous_diseases")),
                _json_list(record.get("allergies")),
                _json_list(record.get("current_medications")),
                _json_list(record.get("family_history")),
                record.get("clinical_summary", ""),
            ),
        )


initialize_database()
