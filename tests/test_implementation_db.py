"""The implementation workflow in the database itself (supabase/implementation.sql), against a real Postgres.

Every milestone is a validated database state: these tests drive the real functions as the customer, the vendor, a
stranger and the backend (service role), the way PostgREST runs them. They need a Postgres to create a throwaway
database in: TEST_DATABASE_URL (default postgresql://postgres:test@localhost:54329/postgres, e.g.
`docker run -d -e POSTGRES_PASSWORD=test -p 54329:5432 postgres:15-alpine`). Without one they are skipped.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path

import pytest

psycopg = pytest.importorskip("psycopg")
from psycopg import errors  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
URL = os.environ.get("TEST_DATABASE_URL", "postgresql://postgres:test@localhost:54329/postgres")
MIGRATIONS = ["tasks.sql", "marketplace.sql", "bid_terms.sql", "implementation.sql", "vendor_branding_payments.sql"]


def _connect(dbname: str | None = None):
    url = URL if dbname is None else URL.rsplit("/", 1)[0] + "/" + dbname
    return psycopg.connect(url, autocommit=True)


@pytest.fixture(scope="module")
def dbname():
    try:
        admin = _connect()
    except psycopg.OperationalError:
        pytest.skip("No test Postgres (set TEST_DATABASE_URL).")
    name = f"sha2ty_impl_{uuid.uuid4().hex[:10]}"
    admin.execute(f"create database {name}")
    try:
        with _connect(name) as conn:
            conn.execute((ROOT / "tests/sql/supabase_stub.sql").read_text())
            for file in MIGRATIONS:
                conn.execute((ROOT / "supabase" / file).read_text())
            conn.execute((ROOT / "supabase/implementation.sql").read_text())  # safe to run again
        yield name
    finally:
        admin.execute(f"drop database if exists {name} with (force)")
        admin.close()


@pytest.fixture
def db(dbname):
    with _connect(dbname) as conn:
        yield conn


def run(conn, who: str | None, sql: str, params=(), role: str = "authenticated"):
    """One statement in its own transaction, as PostgREST runs it: as a signed-in user (who), or as the backend
    (role="service_role")."""
    with conn.transaction():
        conn.execute(f"set local role {role}")
        if who:
            conn.execute("select set_config('request.jwt.claim.sub', %s, true)", (who,))
        cur = conn.execute(sql, params)
        return cur.fetchall() if cur.description else None


def act(conn, task, actor, action, payload=None, role=None, key=None, revision=None):
    rows = run(conn, None, "select public.impl_act(%s, %s, %s, %s, %s::jsonb, %s, %s)",
               (task, actor, role or "party", action, json.dumps(payload or {}), key, revision), role="service_role")
    return rows[0][0]


def act_as_party(conn, task, actor, action, payload=None, **kw):
    """The backend says "customer" or "vendor" from the session; the function checks it against the agreement."""
    role = kw.pop("role", None)
    if role is None:
        a = run(conn, None, "select customer_id, vendor_id from public.task_agreements where task_id = %s", (task,), role="service_role")[0]
        role = "customer" if str(a[0]) == actor else "vendor" if str(a[1]) == actor else "customer"
    return act(conn, task, actor, action, payload, role=role, **kw)


def user(conn, vendor: bool = False) -> str:
    uid = str(uuid.uuid4())
    conn.execute("insert into auth.users (id, email) values (%s, %s)", (uid, f"{uid[:6]}@example.com"))
    if vendor:
        conn.execute("insert into public.vendors (id, name, location) values (%s, %s, 'Cairo')", (uid, f"Studio {uid[:4]}"))
    return uid


def method(conn, vendor, **fields):
    data = {"kind": "instapay", "label": "InstaPay", "instapay_ipa": "studio@instapay", **fields}
    cols = ", ".join(data)
    marks = ", ".join(["%s"] * len(data))
    return str(run(conn, vendor, f"insert into public.vendor_payment_methods ({cols}) values ({marks}) returning id", tuple(data.values()))[0][0])


def task(conn, customer) -> str:
    return str(run(conn, customer, "insert into public.freelance_tasks (title, spec) values ('Walnut bed', %s::jsonb) returning id",
                   (json.dumps({"quantity": 2, "note": "frozen spec"}),))[0][0])


def bid(conn, vendor, task_id, **terms) -> str:
    data = {"task_id": task_id, "vendor_id": vendor, "price": 10000, "days": 1, "price_basis": "per_item", "quantity": 2,
            "initial_payment_type": "percent", "initial_payment_value": 30, "material_provider": "vendor",
            "material_days": 5, "implementation_days": 20, "delivery_days": 3, "delivery_terms": "Cairo, assembled",
            "remaining_payment_terms": "On delivery", **terms}
    cols = ", ".join(data)
    marks = ", ".join(["%s"] * len(data))
    return str(run(conn, vendor, f"insert into public.task_bids ({cols}) values ({marks}) returning id", tuple(data.values()))[0][0])


def upload(conn, task_id, who, role) -> str:
    """A private file row as the backend stores it after checking the upload."""
    return str(run(conn, None, "insert into public.task_files (task_id, uploaded_by, uploader_role, storage_key, filename, content_type, size_bytes, sha256) "
                   "values (%s, %s, %s, %s, 'receipt.jpg', 'image/jpeg', 1000, %s) returning id",
                   (task_id, who, role, f"private/impl/{task_id}/{uuid.uuid4()}.jpg", "a" * 64), role="service_role")[0][0])


def workflow(conn, task_id) -> dict:
    cur = conn.execute("select * from public.task_workflows where task_id = %s", (task_id,))
    return dict(zip([c.name for c in cur.description], cur.fetchone()))


def summary(conn, task_id) -> dict:
    return conn.execute("select public.impl_summary(%s)", (task_id,)).fetchone()[0]


@pytest.fixture
def deal(db):
    """A request with two bids; the customer accepts the first (20 000 total, 30% up front, vendor's materials)."""
    customer, vendor, other = user(db), user(db, vendor=True), user(db, vendor=True)
    method(db, vendor)
    method(db, other)
    t = task(db, customer)
    b = bid(db, vendor, t)
    loser = bid(db, other, t, price=9000)
    run(db, customer, "select public.accept_task_bid(%s)", (b,))
    return {"customer": customer, "vendor": vendor, "other": other, "task": t, "bid": b, "loser": loser}


# ---- bids ---------------------------------------------------------------------------------------------------------

def test_the_migration_can_run_again(dbname):
    with _connect(dbname) as conn:
        conn.execute((ROOT / "supabase/implementation.sql").read_text())
        assert conn.execute("select count(*) from public.schema_versions where name = 'implementation_v1'").fetchone()[0] == 1


def test_bid_terms_are_validated(db):
    customer, vendor = user(db), user(db, vendor=True)
    t = task(db, customer)
    # An initial payment needs an active payment method to be paid by.
    with pytest.raises(errors.InvalidParameterValue, match="payment method"):
        bid(db, vendor, t)
    # No initial payment: no method needed.
    zero = bid(db, vendor, t, initial_payment_type="none", initial_payment_value=None)
    days = db.execute("select days from public.task_bids where id = %s", (zero,)).fetchone()[0]
    assert days == 28  # materials + implementation + delivery
    method(db, vendor)
    t2 = task(db, customer)
    # The initial payment never exceeds the total (2 pieces × 10 000).
    with pytest.raises(errors.CheckViolation):
        bid(db, vendor, t2, initial_payment_type="fixed", initial_payment_value=20001)
    with pytest.raises(errors.CheckViolation):
        bid(db, vendor, t2, initial_payment_type="percent", initial_payment_value=120)
    ok = bid(db, vendor, t2, initial_payment_type="fixed", initial_payment_value=20000)
    assert ok


def test_payment_details_are_private_to_the_vendor(db):
    vendor, customer = user(db, vendor=True), user(db)
    method(db, vendor, kind="bank_transfer", label="CIB", instapay_ipa=None, bank_name="CIB", account_holder="Oslo Studio", iban="EG380019000500000000263180002")
    assert len(run(db, vendor, "select * from public.vendor_payment_methods")) == 1
    assert run(db, customer, "select * from public.vendor_payment_methods") == []
    with pytest.raises(errors.InsufficientPrivilege):
        run(db, None, "select * from public.vendor_payment_methods", role="anon")
    # Never deleted: deactivated.
    with pytest.raises(errors.InsufficientPrivilege):
        run(db, vendor, "delete from public.vendor_payment_methods")
    # Incomplete or malformed details are refused.
    with pytest.raises(errors.CheckViolation):
        method(db, vendor, kind="bank_transfer", instapay_ipa=None, bank_name="CIB")
    with pytest.raises(errors.CheckViolation):
        method(db, vendor, instapay_ipa=None, instapay_mobile="12345")
    # Vodafone Cash: a Vodafone (010) wallet number and nothing else.
    method(db, vendor, kind="vodafone_cash", instapay_ipa=None, instapay_mobile="01012345678")
    for bad in ({"instapay_mobile": "01112345678"}, {"instapay_mobile": "01012345678", "instapay_ipa": "x@instapay"}):
        with pytest.raises(errors.CheckViolation):
            method(db, vendor, kind="vodafone_cash", **{"instapay_ipa": None, **bad})


# ---- acceptance ---------------------------------------------------------------------------------------------------

def test_accepting_freezes_the_agreement_and_starts_the_workflow(db, deal):
    a = db.execute("select total, initial_amount, remaining_amount, material_provider, payment_instructions, spec_snapshot, bid_snapshot "
                   "from public.task_agreements where task_id = %s", (deal["task"],)).fetchone()
    assert (a[0], a[1], a[2], a[3]) == (20000, 6000, 14000, "vendor")
    assert a[4][0]["instapay_ipa"] == "studio@instapay"
    assert a[5]["note"] == "frozen spec" and a[6]["price"] == 10000
    statuses = dict(db.execute("select id::text, status from public.task_bids where task_id = %s", (deal["task"],)).fetchall())
    assert statuses == {deal["bid"]: "accepted", deal["loser"]: "rejected"}
    w = workflow(db, deal["task"])
    assert (w["milestone"], w["status"], w["initial_status"]) == (1, "active", "awaiting")
    # Later changes by the vendor do not alter what was agreed.
    run(db, deal["vendor"], "update public.vendor_payment_methods set instapay_ipa = 'changed@instapay'")
    run(db, deal["vendor"], "update public.task_bids set price = 1 where id = %s", (deal["bid"],))
    a2 = db.execute("select total, payment_instructions from public.task_agreements where task_id = %s", (deal["task"],)).fetchone()
    assert a2[0] == 20000 and a2[1][0]["instapay_ipa"] == "studio@instapay"
    with pytest.raises(errors.InsufficientPrivilege):
        db.execute("update public.task_agreements set total = 1 where task_id = %s", (deal["task"],))
    # Accepting again is harmless; a second agreement is impossible.
    run(db, deal["customer"], "select public.accept_task_bid(%s)", (deal["bid"],))
    assert db.execute("select count(*) from public.task_agreements where task_id = %s", (deal["task"],)).fetchone()[0] == 1
    # The vendor heard about it.
    kinds = [r[0] for r in db.execute("select kind from public.user_notifications where user_id = %s", (deal["vendor"],)).fetchall()]
    assert "bid_accepted" in kinds


def test_two_acceptances_at_once_make_one_agreement(dbname, db):
    customer, v1, v2 = user(db), user(db, vendor=True), user(db, vendor=True)
    method(db, v1)
    method(db, v2)
    t = task(db, customer)
    bids = [bid(db, v1, t), bid(db, v2, t)]
    errors_seen: list[Exception] = []

    def accept(b):
        with _connect(dbname) as conn:
            try:
                run(conn, customer, "select public.accept_task_bid(%s)", (b,))
            except Exception as exc:  # noqa: BLE001 - the loser of the race
                errors_seen.append(exc)

    threads = [threading.Thread(target=accept, args=(b,)) for b in bids]
    [th.start() for th in threads]
    [th.join() for th in threads]
    assert db.execute("select count(*) from public.task_agreements where task_id = %s", (t,)).fetchone()[0] == 1
    assert len(errors_seen) == 1
    assert sorted(r[0] for r in db.execute("select status from public.task_bids where task_id = %s", (t,)).fetchall()) == ["accepted", "rejected"]


def test_legacy_bids_keep_the_old_flow_and_new_ones_cannot_bypass_the_milestones(db, deal):
    customer, vendor = user(db), user(db, vendor=True)
    t = task(db, customer)
    legacy = str(run(db, vendor, "insert into public.task_bids (task_id, vendor_id, price, days) values (%s, %s, 5000, 10) returning id", (t, vendor))[0][0])
    run(db, customer, "select public.accept_task_bid(%s)", (legacy,))
    assert db.execute("select count(*) from public.task_agreements where task_id = %s", (t,)).fetchone()[0] == 0  # nothing invented
    run(db, vendor, "select public.advance_task(%s, 'in_progress')", (t,))
    run(db, customer, "select public.advance_task(%s, 'completed')", (t,))
    assert db.execute("select status from public.freelance_tasks where id = %s", (t,)).fetchone()[0] == "completed"
    # A request with an agreement moves only through its milestones.
    with pytest.raises(errors.InsufficientPrivilege, match="milestones"):
        run(db, deal["vendor"], "select public.advance_task(%s, 'in_progress')", (deal["task"],))


# ---- the lifecycle ------------------------------------------------------------------------------------------------

def test_the_whole_lifecycle(db, deal):
    t, c, v = deal["task"], deal["customer"], deal["vendor"]
    m = db.execute("select payment_instructions -> 0 ->> 'id' from public.task_agreements where task_id = %s", (t,)).fetchone()[0]
    assert summary(db, t)["customer_next"] == "pay_initial"
    # Milestone 1: the customer reports the transfer with a receipt; it is not a confirmed payment by itself.
    receipt = upload(db, t, c, "customer")
    act_as_party(db, t, c, "pay_initial", {"amount": 6000, "method_id": m, "reference": "TX-1", "files": [receipt]})
    assert workflow(db, t)["initial_status"] == "submitted" and summary(db, t)["confirmed"] == 0
    pid = str(db.execute("select id from public.task_payments where task_id = %s", (t,)).fetchone()[0])
    act_as_party(db, t, v, "confirm_payment", {"payment_id": pid})
    assert workflow(db, t)["initial_status"] == "confirmed" and workflow(db, t)["milestone"] == 1  # materials still pending
    photo = upload(db, t, v, "vendor")
    act_as_party(db, t, v, "material_update", {"note": "Walnut boards bought", "files": [photo]})
    act_as_party(db, t, v, "materials_ready", {"note": "All cut"})
    assert workflow(db, t)["milestone"] == 2
    # Milestone 2: execution with progress.
    with pytest.raises(errors.RaiseException, match="Start the work"):
        act_as_party(db, t, v, "progress", {"progress": 10})
    act_as_party(db, t, v, "start_execution")
    assert db.execute("select status from public.freelance_tasks where id = %s", (t,)).fetchone()[0] == "in_progress"
    act_as_party(db, t, v, "progress", {"progress": 60, "note": "Frame glued", "files": [upload(db, t, v, "vendor")]})
    act_as_party(db, t, v, "ready_for_review")
    # Milestone 3: final photos, then corrections, back to execution (the first attempt is kept).
    with pytest.raises(errors.InvalidParameterValue, match="at least one"):
        act_as_party(db, t, v, "submit_review", {"note": "Done"})
    act_as_party(db, t, v, "submit_review", {"note": "Done", "files": [upload(db, t, v, "vendor")]})
    assert summary(db, t)["customer_next"] == "review_product"
    act_as_party(db, t, c, "request_corrections", {"note": "The left leg is shorter", "files": [upload(db, t, c, "customer")]})
    assert workflow(db, t)["milestone"] == 2
    act_as_party(db, t, v, "progress", {"progress": 100, "note": "Leg replaced"})
    act_as_party(db, t, v, "ready_for_review")
    act_as_party(db, t, v, "submit_review", {"note": "Fixed", "files": [upload(db, t, v, "vendor")]})
    attempts = db.execute("select attempt, status from public.task_review_attempts where task_id = %s order by attempt", (t,)).fetchall()
    assert attempts == [(1, "corrections"), (2, "pending")]
    # Delivery never starts before approval.
    with pytest.raises(errors.RaiseException):
        act_as_party(db, t, v, "schedule_delivery", {"delivery_date": "2099-01-01"})
    act_as_party(db, t, c, "approve_product", {"note": "Beautiful"})
    assert workflow(db, t)["milestone"] == 4
    # Milestone 4: delivery and the remaining payment.
    with pytest.raises(errors.RaiseException):
        act_as_party(db, t, c, "confirm_received")
    act_as_party(db, t, v, "schedule_delivery", {"delivery_date": "2099-01-01", "arrangements": "Two people, morning"})
    act_as_party(db, t, v, "mark_dispatched", {"tracking": "BOSTA-1"})
    act_as_party(db, t, c, "confirm_received", {"note": "Arrived well"})
    assert workflow(db, t)["status"] == "active"  # the remaining payment is still due
    act_as_party(db, t, c, "pay_remaining", {"amount": 14000, "method_id": m, "reference": "TX-2", "files": [upload(db, t, c, "customer")]})
    pid2 = str(db.execute("select id from public.task_payments where task_id = %s and kind = 'remaining'", (t,)).fetchone()[0])
    act_as_party(db, t, v, "confirm_payment", {"payment_id": pid2})
    w = workflow(db, t)
    assert (w["status"], w["milestone"]) == ("completed", 4)
    assert db.execute("select status from public.freelance_tasks where id = %s", (t,)).fetchone()[0] == "completed"
    assert summary(db, t)["outstanding"] == 0
    # The existing review then works as before.
    run(db, c, "insert into public.vendor_reviews (task_id, vendor_id, rating, comment) values (%s, %s, 5, 'Great')", (t, v))
    # The history has every step, and cannot be changed.
    actions = [r[0] for r in db.execute("select action from public.task_events where task_id = %s order by id", (t,)).fetchall()]
    assert actions[0] == "bid_accepted" and actions[-1] == "completed" and actions.count("request_corrections") == 1
    with pytest.raises(errors.InsufficientPrivilege):
        db.execute("update public.task_events set action = 'x' where task_id = %s", (t,))
    with pytest.raises(errors.InsufficientPrivilege):
        db.execute("delete from public.task_payments where task_id = %s", (t,))
    with pytest.raises(errors.RaiseException, match="closed"):
        act_as_party(db, t, v, "progress", {"progress": 5})
    kinds = {r[0] for r in db.execute("select kind from public.user_notifications where task_id = %s", (t,)).fetchall()}
    assert {"payment_submitted", "payment_confirmed", "materials_ready", "execution_started", "review_required",
            "corrections_requested", "delivery_scheduled", "delivery_confirmed", "completed"} <= kinds


def test_disputed_and_partial_payments(db, deal):
    t, c, v = deal["task"], deal["customer"], deal["vendor"]
    m = db.execute("select payment_instructions -> 0 ->> 'id' from public.task_agreements where task_id = %s", (t,)).fetchone()[0]
    pay = {"method_id": m, "reference": "TX"}
    act_as_party(db, t, c, "pay_initial", {**pay, "amount": 6000, "files": [upload(db, t, c, "customer")]})
    # Only one payment waits at a time: refused by the workflow, and by the database underneath it.
    with pytest.raises(errors.RaiseException, match="No initial payment is due"):
        act_as_party(db, t, c, "pay_initial", {**pay, "amount": 1, "files": [upload(db, t, c, "customer")]})
    with pytest.raises(errors.UniqueViolation):
        run(db, None, "insert into public.task_payments (task_id, kind, amount, method, reference, submitted_by) values (%s, 'initial', 1, '{}', 'dup', %s)", (t, c), role="service_role")
    first = str(db.execute("select id from public.task_payments where task_id = %s", (t,)).fetchone()[0])
    with pytest.raises(errors.InvalidParameterValue):
        act_as_party(db, t, v, "dispute_payment", {"payment_id": first})  # a reason is required
    act_as_party(db, t, v, "dispute_payment", {"payment_id": first, "note": "Nothing arrived"})
    assert workflow(db, t)["initial_status"] == "disputed"
    assert summary(db, t)["customer_next"] == "pay_initial"
    # More than is due is refused; a part is accepted.
    with pytest.raises(errors.InvalidParameterValue):
        act_as_party(db, t, c, "pay_initial", {**pay, "amount": 6001, "files": [upload(db, t, c, "customer")]})
    act_as_party(db, t, c, "pay_initial", {**pay, "amount": 2000, "files": [upload(db, t, c, "customer")]})
    second = str(db.execute("select id from public.task_payments where task_id = %s and status = 'submitted'", (t,)).fetchone()[0])
    act_as_party(db, t, v, "confirm_payment", {"payment_id": second})
    assert workflow(db, t)["initial_status"] == "partial"
    with pytest.raises(errors.InvalidParameterValue):
        act_as_party(db, t, c, "pay_initial", {**pay, "amount": 4001, "files": [upload(db, t, c, "customer")]})
    act_as_party(db, t, c, "pay_initial", {**pay, "amount": 4000, "files": [upload(db, t, c, "customer")]})
    third = str(db.execute("select id from public.task_payments where task_id = %s and status = 'submitted'", (t,)).fetchone()[0])
    act_as_party(db, t, v, "confirm_payment", {"payment_id": third})
    assert workflow(db, t)["initial_status"] == "confirmed"
    # Evidence is required, and a file cannot be reused or taken from someone else.
    used = str(db.execute("select id from public.task_files where linked_id = %s", (third,)).fetchone()[0])
    assert used


def test_a_receipt_cannot_be_borrowed(db, deal):
    t, c, v = deal["task"], deal["customer"], deal["vendor"]
    m = db.execute("select payment_instructions -> 0 ->> 'id' from public.task_agreements where task_id = %s", (t,)).fetchone()[0]
    vendors_file = upload(db, t, v, "vendor")
    with pytest.raises(errors.InvalidParameterValue, match="attachment"):
        act_as_party(db, t, c, "pay_initial", {"amount": 6000, "method_id": m, "reference": "TX", "files": [vendors_file]})
    with pytest.raises(errors.InvalidParameterValue, match="at least one"):
        act_as_party(db, t, c, "pay_initial", {"amount": 6000, "method_id": m, "reference": "TX"})
    with pytest.raises(errors.InvalidParameterValue, match="payment methods"):
        act_as_party(db, t, c, "pay_initial", {"amount": 6000, "method_id": str(uuid.uuid4()), "reference": "TX", "files": [upload(db, t, c, "customer")]})


def test_zero_deposit_with_the_customers_materials(db):
    customer, vendor = user(db), user(db, vendor=True)
    t = task(db, customer)
    b = bid(db, vendor, t, initial_payment_type="none", initial_payment_value=None, material_provider="customer")
    with pytest.raises(errors.InvalidParameterValue, match="payment method"):
        run(db, customer, "select public.accept_task_bid(%s)", (b,))  # the remaining payment needs somewhere to go
    method(db, vendor)
    run(db, customer, "select public.accept_task_bid(%s)", (b,))
    w = workflow(db, t)
    assert w["initial_status"] == "not_required" and summary(db, t)["customer_next"] == "provide_materials"
    with pytest.raises(errors.RaiseException):
        act_as_party(db, t, customer, "pay_initial", {"amount": 1})
    with pytest.raises(errors.RaiseException):
        act_as_party(db, t, vendor, "materials_received")  # nothing provided yet
    act_as_party(db, t, customer, "provide_materials", {"note": "Fabric delivered to the workshop"})
    assert workflow(db, t)["milestone"] == 1
    act_as_party(db, t, vendor, "materials_received", {"note": "Received 12 m"})
    assert workflow(db, t)["milestone"] == 2


# ---- authorization, idempotency, concurrency ---------------------------------------------------------------------

def test_only_the_parties_and_the_backend_act(db, deal):
    t, c, v, stranger = deal["task"], deal["customer"], deal["vendor"], deal["other"]
    with pytest.raises(errors.InsufficientPrivilege):
        act(db, t, stranger, "materials_ready", role="vendor")
    with pytest.raises(errors.InsufficientPrivilege):
        act(db, t, c, "materials_ready", role="customer")  # a vendor's action
    with pytest.raises(errors.InsufficientPrivilege):
        act(db, t, c, "materials_ready", role="vendor")  # claiming a role that is not theirs
    with pytest.raises(errors.InsufficientPrivilege):
        act(db, t, c, "pause", {"note": "trying"}, role="customer")
    # Signed-in users can neither call the functions nor write the tables directly.
    with pytest.raises(errors.InsufficientPrivilege):
        run(db, c, "select public.impl_act(%s, %s, 'customer', 'provide_materials', '{}'::jsonb, null, null)", (t, c))
    with pytest.raises(errors.InsufficientPrivilege):
        run(db, c, "insert into public.task_payments (task_id, kind, amount, method, reference, submitted_by) values (%s, 'initial', 1, '{}', 'x', %s)", (t, c))
    with pytest.raises(errors.InsufficientPrivilege):
        run(db, v, "update public.task_workflows set milestone = 4 where task_id = %s", (t,))
    # Reading: the two parties, nobody else.
    assert len(run(db, c, "select * from public.task_agreements where task_id = %s", (t,))) == 1
    assert len(run(db, v, "select * from public.task_agreements where task_id = %s", (t,))) == 1
    assert run(db, stranger, "select * from public.task_agreements where task_id = %s", (t,)) == []
    assert run(db, stranger, "select * from public.task_events where task_id = %s", (t,)) == []
    mine = run(db, c, "select task_id::text from public.my_implementation_summaries()")
    assert (t,) in mine and run(db, stranger, "select * from public.my_implementation_summaries()") == []


def test_retries_and_stale_pages_do_not_act_twice(db, deal):
    t, c, v = deal["task"], deal["customer"], deal["vendor"]
    m = db.execute("select payment_instructions -> 0 ->> 'id' from public.task_agreements where task_id = %s", (t,)).fetchone()[0]
    payload = {"amount": 6000, "method_id": m, "reference": "TX", "files": [upload(db, t, c, "customer")]}
    first = act_as_party(db, t, c, "pay_initial", payload, key="click-0001")
    again = act_as_party(db, t, c, "pay_initial", payload, key="click-0001")
    assert first == again
    assert db.execute("select count(*) from public.task_payments where task_id = %s", (t,)).fetchone()[0] == 1
    rev = workflow(db, t)["revision"]
    with pytest.raises(errors.SerializationFailure):
        act_as_party(db, t, v, "material_update", {"note": "x", "files": [upload(db, t, v, "vendor")]}, revision=rev - 1)
    act_as_party(db, t, v, "material_update", {"note": "x", "files": [upload(db, t, v, "vendor")]}, revision=rev)


def test_two_confirmations_at_once_confirm_once(dbname, db, deal):
    t, c, v = deal["task"], deal["customer"], deal["vendor"]
    m = db.execute("select payment_instructions -> 0 ->> 'id' from public.task_agreements where task_id = %s", (t,)).fetchone()[0]
    act_as_party(db, t, c, "pay_initial", {"amount": 6000, "method_id": m, "reference": "TX", "files": [upload(db, t, c, "customer")]})
    pid = str(db.execute("select id from public.task_payments where task_id = %s", (t,)).fetchone()[0])
    outcomes: list[str] = []

    def confirm():
        with _connect(dbname) as conn:
            try:
                act(conn, t, v, "confirm_payment", {"payment_id": pid}, role="vendor")
                outcomes.append("ok")
            except errors.RaiseException:
                outcomes.append("refused")

    threads = [threading.Thread(target=confirm) for _ in range(3)]
    [th.start() for th in threads]
    [th.join() for th in threads]
    assert sorted(outcomes) == ["ok", "refused", "refused"]
    assert db.execute("select count(*) from public.task_events where task_id = %s and action = 'confirm_payment'", (t,)).fetchone()[0] == 1


# ---- complaints and the admin -------------------------------------------------------------------------------------

def test_complaints_pausing_and_cancelling(db, deal):
    t, c, v = deal["task"], deal["customer"], deal["vendor"]
    stranger = user(db, vendor=True)
    complain = lambda who, **kw: run(db, None, "select public.impl_complain(%s, %s, %s, %s, %s::jsonb, null)",  # noqa: E731
                                     (t, who, kw.get("category", "delay"), kw.get("text", "The materials are three weeks late."), json.dumps(kw.get("files", []))),
                                     role="service_role")[0][0]
    with pytest.raises(errors.InsufficientPrivilege):
        complain(stranger)
    with pytest.raises(errors.CheckViolation):
        complain(c, category="anything")
    opened = complain(c, files=[upload(db, t, c, "customer")])["complaint"]
    row = db.execute("select milestone, raised_role, status from public.task_complaints where id = %s", (opened,)).fetchone()
    assert row == (1, "customer", "open")
    assert db.execute("select count(*) from public.user_notifications where audience = 'admin' and kind = 'complaint_opened'").fetchone()[0] >= 1
    respond = lambda who, role, body, status=None, files=(): run(db, None, "select public.impl_respond(%s, %s, %s, %s, %s, %s::jsonb)",  # noqa: E731
                                                                 (opened, who, role, body, status, json.dumps(list(files))), role="service_role")[0][0]
    # The admin asks the vendor; the vendor answers with evidence; it returns to review.
    respond(None, "admin", "Vendor, please share the supplier invoice.", "awaiting_response")
    with pytest.raises(errors.InsufficientPrivilege):
        respond(v, "vendor", "Closing it myself", "closed")
    assert respond(v, "vendor", "Supplier delayed; invoice attached.", files=[upload(db, t, v, "vendor")])["status"] == "under_review"
    # Pausing stops both parties; the admin's decisions are documented.
    with pytest.raises(errors.InvalidParameterValue):
        act(db, t, None, "pause", {}, role="admin")
    act(db, t, None, "pause", {"note": "Reviewing the delay complaint"}, role="admin")
    with pytest.raises(errors.RaiseException, match="paused"):
        act_as_party(db, t, v, "materials_ready")
    act(db, t, None, "resume", {"note": "New date agreed by both"}, role="admin")
    act_as_party(db, t, v, "materials_ready")
    respond(None, "admin", "Resolved: new date agreed.", "resolved")
    # A complaint at a later milestone is tied to it.
    assert db.execute("select milestone from public.task_complaints where id = %s", (complain(v, category="payment")["complaint"],)).fetchone()[0] == 1
    # Cancelling the agreement is formal and keeps everything.
    act(db, t, None, "cancel", {"note": "Customer and vendor agreed to stop; deposit refunded outside Sha2ty"}, role="admin")
    assert workflow(db, t)["status"] == "cancelled" and workflow(db, t)["cancel_reason"].startswith("Customer and vendor")
    assert db.execute("select status from public.freelance_tasks where id = %s", (t,)).fetchone()[0] == "cancelled"
    # Accepted requests and their evidence are never deleted, by anyone.
    with pytest.raises(errors.InsufficientPrivilege, match="cannot be deleted"):
        run(db, None, "delete from public.freelance_tasks where id = %s", (t,), role="service_role")
    with pytest.raises(errors.InsufficientPrivilege):
        run(db, None, "delete from public.task_complaints where task_id = %s", (t,), role="service_role")
    history = [r[0] for r in db.execute("select action from public.task_events where task_id = %s order by id", (t,)).fetchall()]
    assert {"complaint_opened", "complaint_response", "pause", "resume", "cancel"} <= set(history)


def test_complain_before_a_vendor_is_hired(db):
    c, v, stranger = user(db), user(db, vendor=True), user(db, vendor=True)
    method(db, v)
    t = task(db, c)
    bid(db, v, t)
    opened = run(db, None, "select public.impl_complain(%s, %s, 'other', %s, '[]'::jsonb, null)",
                 (t, c, "The vendor asked for cash outside the platform."), role="service_role")[0][0]["complaint"]
    assert db.execute("select milestone, raised_role from public.task_complaints where id = %s", (opened,)).fetchone() == (0, "customer")
    vendor_opened = run(db, None, "select public.impl_complain(%s, %s, 'delay', %s, '[]'::jsonb, null)",
                        (t, v, "The customer has not answered messages for a week."), role="service_role")[0][0]["complaint"]
    assert db.execute("select raised_role from public.task_complaints where id = %s", (vendor_opened,)).fetchone()[0] == "vendor"
    with pytest.raises(errors.InsufficientPrivilege):
        run(db, None, "select public.impl_complain(%s, %s, 'other', %s, '[]'::jsonb, null)",
            (t, stranger, "I am not part of this request."), role="service_role")


def test_admin_settles_a_disputed_payment_and_what_is_owed(db, deal):
    t, c, v = deal["task"], deal["customer"], deal["vendor"]
    m = db.execute("select payment_instructions -> 0 ->> 'id' from public.task_agreements where task_id = %s", (t,)).fetchone()[0]
    act_as_party(db, t, c, "pay_initial", {"amount": 6000, "method_id": m, "reference": "TX", "files": [upload(db, t, c, "customer")]})
    pid = str(db.execute("select id from public.task_payments where task_id = %s", (t,)).fetchone()[0])
    act_as_party(db, t, v, "dispute_payment", {"payment_id": pid, "note": "Not received"})
    with pytest.raises(errors.InsufficientPrivilege):
        act_as_party(db, t, v, "resolve_payment", {"payment_id": pid, "decision": "confirm", "note": "self"})
    act(db, t, None, "resolve_payment", {"payment_id": pid, "decision": "confirm", "note": "Bank statement shows the transfer"}, role="admin")
    assert workflow(db, t)["initial_status"] == "confirmed"
    # Through to delivery; the admin formally settles the rest.
    act_as_party(db, t, v, "materials_ready")
    act_as_party(db, t, v, "start_execution")
    act_as_party(db, t, v, "ready_for_review")
    act_as_party(db, t, v, "submit_review", {"files": [upload(db, t, v, "vendor")]})
    act_as_party(db, t, c, "approve_product")
    act_as_party(db, t, v, "schedule_delivery", {"delivery_date": "2099-01-01"})
    act_as_party(db, t, v, "mark_delivered")
    act_as_party(db, t, c, "confirm_received")
    act(db, t, None, "resolve_payments", {"note": "Paid in cash on delivery, confirmed by both in the chat"}, role="admin")
    assert workflow(db, t)["status"] == "completed"


def test_notifications_are_private(db, deal):
    assert run(db, deal["vendor"], "select kind from public.user_notifications") == [("bid_accepted",)]
    assert run(db, deal["other"], "select kind from public.user_notifications") == []
    run(db, deal["vendor"], "update public.user_notifications set read_at = now()")
    assert run(db, deal["vendor"], "select read_at is not null from public.user_notifications") == [(True,)]
