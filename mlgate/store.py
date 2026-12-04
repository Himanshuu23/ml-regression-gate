import sqlite3
import time

SCHEMA = """
create table if not exists runs (
    id integer primary key autoincrement,
    ts real not null,
    commit_sha text,
    device text,
    backend text,
    jax text,
    driver text,
    cuda text,
    inject text,
    status text not null default 'unchecked'
);
create table if not exists results (
    run_id integer not null references runs(id),
    key text not null,
    value real not null
);
create table if not exists checks (
    run_id integer not null references runs(id),
    key text not null,
    baseline real not null,
    value real not null,
    delta_pct real not null,
    ok integer not null
);
"""


def connect(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def insert_run(conn, info, results):
    cur = conn.execute(
        "insert into runs (ts, commit_sha, device, backend, jax, driver, cuda, inject)"
        " values (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            time.time(),
            info["commit"],
            info["device"],
            info["backend"],
            info["jax"],
            info["driver"],
            info["cuda"],
            info["inject"],
        ),
    )
    run_id = cur.lastrowid
    conn.executemany(
        "insert into results (run_id, key, value) values (?, ?, ?)",
        [(run_id, key, value) for key, value in results.items()],
    )
    conn.commit()
    return run_id


def latest_run_id(conn):
    row = conn.execute("select max(id) as id from runs").fetchone()
    return row["id"]


def get_run(conn, run_id):
    return conn.execute("select * from runs where id = ?", (run_id,)).fetchone()


def load_results(conn, run_id):
    rows = conn.execute(
        "select key, value from results where run_id = ?", (run_id,)
    ).fetchall()
    return {row["key"]: row["value"] for row in rows}


def save_checks(conn, run_id, checks):
    conn.execute("delete from checks where run_id = ?", (run_id,))
    conn.executemany(
        "insert into checks (run_id, key, baseline, value, delta_pct, ok)"
        " values (?, ?, ?, ?, ?, ?)",
        [
            (
                run_id,
                c["key"],
                c["baseline"],
                c["value"],
                c["delta_pct"],
                int(c["ok"]),
            )
            for c in checks
        ],
    )
    status = "pass" if all(c["ok"] for c in checks) else "fail"
    conn.execute("update runs set status = ? where id = ?", (status, run_id))
    conn.commit()
    return status


def load_checks(conn, run_id):
    return conn.execute(
        "select * from checks where run_id = ? order by key", (run_id,)
    ).fetchall()
