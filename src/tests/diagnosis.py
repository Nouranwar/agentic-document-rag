"""Find where the ingested vectors actually live.

Scans several local Postgres ports, every database on each, and prints the
tables and any vector columns (vector / halfvec / sparsevec).

Run:  python -m src.tests.diagnosis_all
"""
import psycopg

HOST = "localhost"
USER = "postgres"
PASSWORD = "postgres"
PORTS = [5432, 5433, 5434, 5435]
VECTOR_TYPES = ["vector", "halfvec", "sparsevec"]


def connect(port: int, dbname: str):
    return psycopg.connect(
        host=HOST, port=port, user=USER, password=PASSWORD,
        dbname=dbname, connect_timeout=3, autocommit=True,
    )


def scan(port: int) -> None:
    try:
        admin = connect(port, "postgres")
    except Exception as e:
        print(f"\nport {port}: cannot connect ({type(e).__name__})")
        return

    dbs = [r[0] for r in admin.execute(
        "SELECT datname FROM pg_database WHERE NOT datistemplate ORDER BY 1"
    ).fetchall()]
    admin.close()
    print(f"\nport {port}: databases = {dbs}")

    for db in dbs:
        try:
            with connect(port, db) as conn:
                tables = conn.execute(
                    "SELECT table_schema, table_name FROM information_schema.tables "
                    "WHERE table_schema NOT IN ('pg_catalog', 'information_schema') "
                    "AND table_type = 'BASE TABLE' ORDER BY 1, 2"
                ).fetchall()
                vec_cols = conn.execute(
                    "SELECT table_schema, table_name, column_name, udt_name "
                    "FROM information_schema.columns WHERE udt_name = ANY(%s)",
                    (VECTOR_TYPES,),
                ).fetchall()
        except Exception as e:
            print(f"  [{db}] cannot inspect ({type(e).__name__}: {e})")
            continue

        print(f"  [{db}] tables         : {[f'{s}.{t}' for s, t in tables]}")
        print(f"  [{db}] vector columns : {vec_cols}")


if __name__ == "__main__":
    for p in PORTS:
        scan(p)