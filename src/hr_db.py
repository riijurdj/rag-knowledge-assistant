import os
import sqlite3


def init_db(path: str = "data/hr.db") -> None:
    """Create the employees and leave_balances tables if they don't exist."""

    os.makedirs(os.path.dirname(path), exist_ok=True)

    conn = sqlite3.connect(path)

    try:
        conn.execute("PRAGMA foreign_keys = ON")

        conn.execute("""
            CREATE TABLE IF NOT EXISTS employees (
                employee_id TEXT PRIMARY KEY,
                name TEXT,
                team TEXT,
                email TEXT,
                employment_type TEXT,
                is_hr_approver INTEGER NOT NULL DEFAULT 0
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS leave_balances (
                employee_id TEXT,
                leave_type TEXT,
                entitled_days INTEGER,
                used_days INTEGER,
                PRIMARY KEY (employee_id, leave_type),
                FOREIGN KEY (employee_id) REFERENCES employees (employee_id)
            )
        """)

        conn.commit()

    finally:
        conn.close()


# 6 employees: 2 HR (both approvers), 2 Sales, 2 Engineering.
# All full-time, matching leave_policy.pdf's 18 annual / 10 sick days.
# used_days values are illustrative seed data, each within its entitlement.
_EMPLOYEES = [
    ("E001", "Asha Verma",  "HR",          "asha.verma@company.com",  "full-time", 1),
    ("E002", "Rohan Mehta", "HR",          "rohan.mehta@company.com", "full-time", 1),
    ("E003", "Priya Nair",  "Sales",       "priya.nair@company.com",  "full-time", 0),
    ("E004", "Karan Shah",  "Sales",       "karan.shah@company.com",  "full-time", 0),
    ("E005", "Divya Iyer",  "Engineering", "divya.iyer@company.com",  "full-time", 0),
    ("E006", "Arjun Rao",   "Engineering", "arjun.rao@company.com",   "full-time", 0),
]

# (employee_id, leave_type, entitled_days, used_days)
_LEAVE_BALANCES = [
    ("E001", "annual", 18, 4), ("E001", "sick", 10, 1),
    ("E002", "annual", 18, 6), ("E002", "sick", 10, 0),
    ("E003", "annual", 18, 10), ("E003", "sick", 10, 2),
    ("E004", "annual", 18, 3), ("E004", "sick", 10, 4),
    ("E005", "annual", 18, 8), ("E005", "sick", 10, 1),
    ("E006", "annual", 18, 2), ("E006", "sick", 10, 3),
]


def seed_db(path: str = "data/hr.db") -> None:
    """Seed employees and leave_balances. Safe to run more than once."""

    init_db(path)

    conn = sqlite3.connect(path)

    try:
        conn.execute("PRAGMA foreign_keys = ON")

        conn.executemany(
            """
            INSERT OR REPLACE INTO employees
                (employee_id, name, team, email, employment_type, is_hr_approver)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            _EMPLOYEES
        )

        conn.executemany(
            """
            INSERT OR REPLACE INTO leave_balances
                (employee_id, leave_type, entitled_days, used_days)
            VALUES (?, ?, ?, ?)
            """,
            _LEAVE_BALANCES
        )

        conn.commit()

    finally:
        conn.close()


def get_leave_balance(employee_id: str, path: str = "data/hr.db") -> list[dict]:
    """Return each leave type for employee_id as {leave_type, entitled, used, remaining}."""

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row

    try:
        rows = conn.execute(
            """
            SELECT leave_type, entitled_days, used_days
            FROM leave_balances
            WHERE employee_id = ?
            """,
            (employee_id,)
        ).fetchall()

        return [
            {
                "leave_type": row["leave_type"],
                "entitled": row["entitled_days"],
                "used": row["used_days"],
                "remaining": row["entitled_days"] - row["used_days"]
            }
            for row in rows
        ]

    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    print("hr.db initialized.")
