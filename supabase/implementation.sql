-- Implementation workflow v1: vendor payment methods, structured bid terms, the agreement frozen when a bid is
-- accepted, four validated milestones (initial payment and materials → execution → product review → delivery),
-- payment evidence, complaints and an immutable history.
--
-- Run after tasks.sql, marketplace.sql and bid_terms.sql. Safe to run more than once (versioned in schema_versions).
--
-- Money never passes through Sha2ty: customers pay vendors directly. These tables only record evidence and each
-- party's confirmation; a receipt is never a confirmed payment by itself.
--
-- Every change goes through public.impl_act / public.impl_complain / public.impl_respond (security definer). They
-- are executable only by the service role: the backend authenticates the person, then passes who acts. Each one
-- checks that person's role on the request itself, locks the workflow row, validates the transition and writes the
-- history and notifications in the same transaction. Signed-in users may read (row-level security) but never write
-- these tables directly.

create table if not exists public.schema_versions (
  name text primary key,
  applied_at timestamptz not null default now()
);

-- ---------------------------------------------------------------------------------------------------------------
-- 1. Vendor payment methods (private: the vendor only; customers see the copy frozen into their agreement).
-- ---------------------------------------------------------------------------------------------------------------
create table if not exists public.vendor_payment_methods (
  id uuid primary key default gen_random_uuid(),
  vendor_id uuid not null references public.vendors (id) on delete restrict default auth.uid(),
  kind text not null check (kind in ('bank_transfer', 'instapay')),
  label text not null default '' check (char_length(label) <= 80),
  bank_name text check (bank_name is null or char_length(bank_name) between 2 and 120),
  account_holder text check (account_holder is null or char_length(account_holder) between 2 and 120),
  account_number text check (account_number is null or account_number ~ '^[0-9]{6,34}$'),
  iban text check (iban is null or iban ~ '^[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}$'),
  instapay_mobile text check (instapay_mobile is null or instapay_mobile ~ '^(\+20|0)1[0125][0-9]{8}$'),
  instapay_ipa text check (instapay_ipa is null or instapay_ipa ~* '^[a-z0-9._-]{2,64}@instapay$'),
  is_active boolean not null default true,
  is_preferred boolean not null default false,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  constraint payment_method_complete check (
    (kind = 'bank_transfer' and bank_name is not null and account_holder is not null and (account_number is not null or iban is not null)
      and instapay_mobile is null and instapay_ipa is null)
    or (kind = 'instapay' and (instapay_mobile is not null or instapay_ipa is not null)
      and bank_name is null and account_number is null and iban is null)
  ),
  constraint payment_method_preferred_active check (not is_preferred or is_active)
);
create index if not exists vendor_payment_methods_vendor on public.vendor_payment_methods (vendor_id);
create unique index if not exists vendor_payment_methods_one_preferred on public.vendor_payment_methods (vendor_id) where is_preferred;

alter table public.vendor_payment_methods enable row level security;
revoke all on public.vendor_payment_methods from anon, authenticated;
grant select, insert on public.vendor_payment_methods to authenticated;
grant update (label, bank_name, account_holder, account_number, iban, instapay_mobile, instapay_ipa, is_active, is_preferred, updated_at)
  on public.vendor_payment_methods to authenticated;

drop policy if exists payment_methods_own_read on public.vendor_payment_methods;
create policy payment_methods_own_read on public.vendor_payment_methods for select to authenticated using (vendor_id = auth.uid());
drop policy if exists payment_methods_own_insert on public.vendor_payment_methods;
create policy payment_methods_own_insert on public.vendor_payment_methods for insert to authenticated
  with check (vendor_id = auth.uid() and exists (select 1 from public.vendors where id = auth.uid()));
drop policy if exists payment_methods_own_update on public.vendor_payment_methods;
create policy payment_methods_own_update on public.vendor_payment_methods for update to authenticated
  using (vendor_id = auth.uid()) with check (vendor_id = auth.uid());
-- No delete policy: a method is deactivated, never deleted (agreements keep their own frozen copy anyway).

-- Choosing a preferred method un-prefers the vendor's others (one statement from the client).
create or replace function public.payment_method_prefer() returns trigger
  language plpgsql security definer set search_path = public as $$
begin
  if new.is_preferred then
    update public.vendor_payment_methods set is_preferred = false where vendor_id = new.vendor_id and id <> new.id and is_preferred;
  end if;
  new.updated_at := now();
  return new;
end $$;
drop trigger if exists payment_method_prefer on public.vendor_payment_methods;
create trigger payment_method_prefer before insert or update on public.vendor_payment_methods
  for each row execute function public.payment_method_prefer();

-- ---------------------------------------------------------------------------------------------------------------
-- 2. Structured bid terms. A bid with initial_payment_type set is a "v2" bid: accepting it starts the workflow.
--    Older bids keep their text terms and the old flow (no agreement is invented for them).
-- ---------------------------------------------------------------------------------------------------------------
alter table public.task_bids
  add column if not exists initial_payment_type text check (initial_payment_type in ('none', 'fixed', 'percent')),
  add column if not exists initial_payment_value numeric check (initial_payment_value is null or initial_payment_value >= 0),
  add column if not exists material_provider text check (material_provider in ('vendor', 'customer', 'shared')),
  add column if not exists material_days integer check (material_days is null or material_days between 0 and 365),
  add column if not exists implementation_days integer check (implementation_days is null or implementation_days between 1 and 730),
  add column if not exists delivery_days integer check (delivery_days is null or delivery_days between 0 and 365),
  add column if not exists delivery_terms text not null default '' check (char_length(delivery_terms) <= 600),
  add column if not exists remaining_payment_terms text not null default '' check (char_length(remaining_payment_terms) <= 600);

do $$ begin
  alter table public.task_bids add constraint bid_terms_v2_complete check (
    initial_payment_type is null
    or (material_provider is not null and material_days is not null and implementation_days is not null and delivery_days is not null
        and (initial_payment_type = 'none' or initial_payment_value is not null))
  );
exception when duplicate_object then null; end $$;
do $$ begin
  -- The initial payment never exceeds the bid's total (price × pieces when quoted per piece).
  alter table public.task_bids add constraint bid_initial_within_total check (
    initial_payment_type is null or initial_payment_type = 'none'
    or (initial_payment_type = 'percent' and initial_payment_value <= 100)
    or (initial_payment_type = 'fixed' and initial_payment_value <= case when price_basis = 'per_item' then price * coalesce(quantity, 1) else price end)
  );
exception when duplicate_object then null; end $$;

-- A bid's total and initial payment, as the agreement freezes them.
create or replace function public.bid_total(b public.task_bids) returns numeric
  language sql immutable as $$ select round(case when b.price_basis = 'per_item' then b.price * coalesce(b.quantity, 1) else b.price end, 2) $$;
create or replace function public.bid_initial_amount(b public.task_bids) returns numeric
  language sql immutable as $$
    select case b.initial_payment_type
      when 'fixed' then round(b.initial_payment_value, 2)
      when 'percent' then round(public.bid_total(b) * b.initial_payment_value / 100, 2)
      else 0 end $$;

-- v2 bids: the overall duration is the sum of the phases; a bid asking for an initial payment needs an active
-- payment method to be paid by.
create or replace function public.bid_terms_check() returns trigger
  language plpgsql security definer set search_path = public as $$
begin
  if new.initial_payment_type is not null then
    new.days := greatest(1, new.material_days + new.implementation_days + new.delivery_days);
    if new.status = 'submitted' and public.bid_initial_amount(new) > 0
       and not exists (select 1 from public.vendor_payment_methods where vendor_id = new.vendor_id and is_active) then
      raise exception 'Add an active payment method in your settings before asking for an initial payment.' using errcode = '22023';
    end if;
  end if;
  return new;
end $$;
drop trigger if exists bid_terms_check on public.task_bids;
create trigger bid_terms_check before insert or update on public.task_bids for each row execute function public.bid_terms_check();

grant update (price, days, note, status, updated_at, price_basis, quantity, material, fabric, installation, warranty, payment_terms,
  initial_payment_type, initial_payment_value, material_provider, material_days, implementation_days, delivery_days, delivery_terms, remaining_payment_terms)
  on public.task_bids to authenticated;

-- ---------------------------------------------------------------------------------------------------------------
-- 3. The agreement (frozen at acceptance) and the workflow.
-- ---------------------------------------------------------------------------------------------------------------
create table if not exists public.task_agreements (
  task_id uuid primary key references public.freelance_tasks (id) on delete restrict,
  bid_id uuid not null unique references public.task_bids (id) on delete restrict,
  vendor_id uuid not null references public.vendors (id) on delete restrict,
  customer_id uuid not null,
  currency text not null default 'EGP',
  total numeric not null check (total >= 0),
  initial_amount numeric not null check (initial_amount >= 0),
  remaining_amount numeric not null check (remaining_amount >= 0),
  material_provider text not null check (material_provider in ('vendor', 'customer', 'shared')),
  material_days integer not null,
  implementation_days integer not null,
  delivery_days integer not null,
  design_version_id uuid,
  bid_snapshot jsonb not null,
  spec_snapshot jsonb not null,
  payment_instructions jsonb not null default '[]'::jsonb,
  accepted_at timestamptz not null default now(),
  check (initial_amount + remaining_amount = total)
);

create table if not exists public.task_workflows (
  task_id uuid primary key references public.task_agreements (task_id) on delete restrict,
  milestone smallint not null default 1 check (milestone between 1 and 4),
  status text not null default 'active' check (status in ('active', 'paused', 'completed', 'cancelled')),
  initial_status text not null check (initial_status in ('not_required', 'awaiting', 'submitted', 'partial', 'confirmed', 'disputed', 'resolved')),
  remaining_status text not null check (remaining_status in ('not_required', 'awaiting', 'submitted', 'partial', 'confirmed', 'disputed', 'resolved')),
  materials_ready_at timestamptz,
  customer_materials_at timestamptz,
  vendor_received_materials_at timestamptz,
  execution_started_at timestamptz,
  progress smallint not null default 0 check (progress between 0 and 100),
  delivery_date date,
  delivery_arrangements text not null default '',
  delivery_tracking text not null default '',
  dispatched_at timestamptz,
  delivered_at timestamptz,
  received_at timestamptz,
  completed_at timestamptz,
  paused_reason text,
  cancel_reason text,
  revision integer not null default 0,
  updated_at timestamptz not null default now()
);

create table if not exists public.task_milestones (
  task_id uuid not null references public.task_workflows (task_id) on delete restrict,
  n smallint not null check (n between 1 and 4),
  kind text not null check (kind in ('initial_payment_materials', 'execution', 'review', 'delivery')),
  status text not null default 'upcoming' check (status in ('upcoming', 'active', 'completed')),
  started_at timestamptz,
  completed_at timestamptz,
  primary key (task_id, n)
);

create table if not exists public.task_files (
  id uuid primary key default gen_random_uuid(),
  task_id uuid not null references public.freelance_tasks (id) on delete restrict,
  uploaded_by uuid,
  uploader_role text not null check (uploader_role in ('customer', 'vendor', 'admin')),
  storage_key text not null unique check (storage_key like 'private/%'),
  filename text not null check (char_length(filename) between 1 and 160),
  content_type text not null check (content_type in ('image/jpeg', 'image/png', 'image/webp', 'video/mp4', 'video/webm', 'video/quicktime', 'application/pdf')),
  size_bytes bigint not null check (size_bytes > 0 and size_bytes <= 104857600),
  sha256 text not null check (sha256 ~ '^[0-9a-f]{64}$'),
  linked_type text check (linked_type in ('payment', 'material', 'progress', 'review', 'delivery', 'complaint', 'response')),
  linked_id uuid,
  created_at timestamptz not null default now()
);
create index if not exists task_files_link on public.task_files (linked_type, linked_id);

create table if not exists public.task_payments (
  id uuid primary key default gen_random_uuid(),
  task_id uuid not null references public.task_workflows (task_id) on delete restrict,
  kind text not null check (kind in ('initial', 'remaining')),
  amount numeric not null check (amount > 0),
  method jsonb not null,
  reference text not null check (char_length(reference) between 1 and 120),
  note text not null default '' check (char_length(note) <= 1000),
  status text not null default 'submitted' check (status in ('submitted', 'confirmed', 'disputed', 'voided')),
  submitted_by uuid not null,
  submitted_at timestamptz not null default now(),
  decided_by uuid,
  decided_role text check (decided_role in ('vendor', 'admin')),
  decision_note text not null default '' check (char_length(decision_note) <= 1000),
  decided_at timestamptz
);
-- One payment of a kind waits for the vendor at a time (no duplicates from double clicks or two tabs).
create unique index if not exists task_payments_one_pending on public.task_payments (task_id, kind) where status = 'submitted';

create table if not exists public.task_material_records (
  id uuid primary key default gen_random_uuid(),
  task_id uuid not null references public.task_workflows (task_id) on delete restrict,
  kind text not null check (kind in ('vendor_update', 'vendor_ready', 'customer_provided', 'vendor_received')),
  note text not null default '' check (char_length(note) <= 2000),
  created_by uuid not null,
  created_at timestamptz not null default now()
);

create table if not exists public.task_progress_updates (
  id uuid primary key default gen_random_uuid(),
  task_id uuid not null references public.task_workflows (task_id) on delete restrict,
  progress smallint not null check (progress between 0 and 100),
  note text not null default '' check (char_length(note) <= 2000),
  created_by uuid not null,
  created_at timestamptz not null default now()
);

create table if not exists public.task_review_attempts (
  id uuid primary key default gen_random_uuid(),
  task_id uuid not null references public.task_workflows (task_id) on delete restrict,
  attempt integer not null check (attempt > 0),
  status text not null default 'awaiting_submission' check (status in ('awaiting_submission', 'pending', 'approved', 'corrections')),
  vendor_note text not null default '' check (char_length(vendor_note) <= 2000),
  submitted_at timestamptz,
  customer_note text not null default '' check (char_length(customer_note) <= 2000),
  decided_at timestamptz,
  created_at timestamptz not null default now(),
  unique (task_id, attempt)
);
create unique index if not exists task_review_one_open on public.task_review_attempts (task_id) where status in ('awaiting_submission', 'pending');

create table if not exists public.task_delivery_records (
  id uuid primary key default gen_random_uuid(),
  task_id uuid not null references public.task_workflows (task_id) on delete restrict,
  kind text not null check (kind in ('scheduled', 'dispatched', 'delivered', 'received')),
  delivery_date date,
  arrangements text not null default '' check (char_length(arrangements) <= 1000),
  tracking text not null default '' check (char_length(tracking) <= 300),
  note text not null default '' check (char_length(note) <= 1000),
  created_by uuid not null,
  created_at timestamptz not null default now()
);

create table if not exists public.task_complaints (
  id uuid primary key default gen_random_uuid(),
  task_id uuid not null references public.freelance_tasks (id) on delete restrict,
  milestone smallint not null check (milestone between 0 and 4),
  category text not null check (category in ('payment', 'materials', 'delay', 'quality', 'delivery', 'other')),
  description text not null check (char_length(description) between 10 and 4000),
  raised_by uuid not null,
  raised_role text not null check (raised_role in ('customer', 'vendor')),
  status text not null default 'open' check (status in ('open', 'under_review', 'awaiting_response', 'resolved', 'closed')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists task_complaints_task on public.task_complaints (task_id, created_at);
create index if not exists task_complaints_status on public.task_complaints (status, created_at);
-- Existing databases created complaints only after an agreement (FK to task_workflows, milestone 1–4).
alter table public.task_complaints drop constraint if exists task_complaints_task_id_fkey;
alter table public.task_complaints add constraint task_complaints_task_id_fkey
  foreign key (task_id) references public.freelance_tasks (id) on delete restrict;
alter table public.task_complaints drop constraint if exists task_complaints_milestone_check;
alter table public.task_complaints add constraint task_complaints_milestone_check check (milestone between 0 and 4);

create table if not exists public.task_complaint_responses (
  id uuid primary key default gen_random_uuid(),
  complaint_id uuid not null references public.task_complaints (id) on delete restrict,
  author_id uuid,
  author_role text not null check (author_role in ('customer', 'vendor', 'admin')),
  body text not null check (char_length(body) between 1 and 4000),
  status_change text check (status_change in ('open', 'under_review', 'awaiting_response', 'resolved', 'closed')),
  created_at timestamptz not null default now()
);

-- The request's history: every action, in order, never edited.
create table if not exists public.task_events (
  id bigint generated always as identity primary key,
  task_id uuid not null references public.freelance_tasks (id) on delete restrict,
  actor_id uuid,
  actor_role text not null check (actor_role in ('customer', 'vendor', 'admin', 'system')),
  action text not null,
  milestone smallint,
  data jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);
create index if not exists task_events_task on public.task_events (task_id, id);

-- Retried requests (a timeout, a double click) give back the first answer instead of acting twice.
create table if not exists public.task_action_keys (
  task_id uuid not null references public.freelance_tasks (id) on delete restrict,
  key text not null check (char_length(key) between 8 and 80),
  action text not null,
  result jsonb not null,
  created_at timestamptz not null default now(),
  primary key (task_id, key)
);

-- In-app notifications (the bell). user_id null: the admin console's.
create table if not exists public.user_notifications (
  id uuid primary key default gen_random_uuid(),
  user_id uuid,
  audience text not null default 'user' check (audience in ('user', 'admin')),
  task_id uuid references public.freelance_tasks (id) on delete cascade,
  kind text not null,
  data jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  read_at timestamptz,
  check ((audience = 'user') = (user_id is not null))
);
create index if not exists user_notifications_user on public.user_notifications (user_id, created_at desc) where audience = 'user';
create index if not exists user_notifications_admin on public.user_notifications (created_at desc) where audience = 'admin';

-- Evidence and history are append-only: no updates to history, no deletes anywhere.
create or replace function public.impl_no_delete() returns trigger
  language plpgsql as $$
begin
  raise exception 'Implementation records are kept: they cannot be deleted.' using errcode = '42501';
end $$;
create or replace function public.impl_no_update() returns trigger
  language plpgsql as $$
begin
  raise exception 'Implementation history cannot be changed.' using errcode = '42501';
end $$;
do $$
declare t text;
begin
  foreach t in array array['task_agreements', 'task_workflows', 'task_milestones', 'task_files', 'task_payments', 'task_material_records',
    'task_progress_updates', 'task_review_attempts', 'task_delivery_records', 'task_complaints', 'task_complaint_responses', 'task_events'] loop
    execute format('drop trigger if exists %I_keep on public.%I', t, t);
    execute format('create trigger %I_keep before delete on public.%I for each row execute function public.impl_no_delete()', t, t);
  end loop;
  foreach t in array array['task_agreements', 'task_events', 'task_material_records', 'task_progress_updates', 'task_delivery_records', 'task_complaint_responses'] loop
    execute format('drop trigger if exists %I_frozen on public.%I', t, t);
    execute format('create trigger %I_frozen before update on public.%I for each row execute function public.impl_no_update()', t, t);
  end loop;
end $$;

-- An accepted request (one with an agreement) is never deleted: it is cancelled through the workflow instead.
create or replace function public.task_keep_accepted() returns trigger
  language plpgsql security definer set search_path = public as $$
begin
  if exists (select 1 from public.task_agreements where task_id = old.id) then
    raise exception 'Accepted requests cannot be deleted. Ask an admin to cancel the agreement instead.' using errcode = '42501';
  end if;
  return old;
end $$;
drop trigger if exists task_keep_accepted on public.freelance_tasks;
create trigger task_keep_accepted before delete on public.freelance_tasks for each row execute function public.task_keep_accepted();

-- Row-level security: the customer and the hired vendor read their request's implementation; nobody writes directly.
create or replace function public.impl_party(task uuid) returns boolean
  language sql stable security definer set search_path = public as $$
    select exists (select 1 from public.task_agreements a where a.task_id = task and auth.uid() in (a.customer_id, a.vendor_id)) $$;
grant execute on function public.impl_party(uuid) to authenticated;

-- The customer, a bidding or chatting vendor, the exclusive vendor, or the hired vendor: they may raise and read
-- complaints at any request step, including before an agreement exists.
create or replace function public.impl_involved(task uuid) returns boolean
  language sql stable security definer set search_path = public as $$
    select exists (
      select 1 from public.freelance_tasks t where t.id = task and (
        t.customer_id = auth.uid()
        or t.exclusive_vendor_id = auth.uid()
        or exists (select 1 from public.task_agreements a where a.task_id = t.id and auth.uid() in (a.customer_id, a.vendor_id))
        or exists (select 1 from public.task_bids b where b.task_id = t.id and b.vendor_id = auth.uid())
        or exists (select 1 from public.task_messages m where m.task_id = t.id and m.vendor_id = auth.uid())
      )
    ) $$;
grant execute on function public.impl_involved(uuid) to authenticated;

do $$
declare t text;
begin
  foreach t in array array['task_agreements', 'task_workflows', 'task_milestones', 'task_files', 'task_payments', 'task_material_records',
    'task_progress_updates', 'task_review_attempts', 'task_delivery_records', 'task_complaints', 'task_events', 'task_action_keys'] loop
    execute format('alter table public.%I enable row level security', t);
    execute format('revoke all on public.%I from anon, authenticated', t);
  end loop;
  foreach t in array array['task_agreements', 'task_workflows', 'task_milestones', 'task_files', 'task_payments', 'task_material_records',
    'task_progress_updates', 'task_review_attempts', 'task_delivery_records', 'task_complaints', 'task_events'] loop
    execute format('grant select on public.%I to authenticated', t);
    execute format('drop policy if exists %I_party on public.%I', t, t);
    execute format('create policy %I_party on public.%I for select to authenticated using (public.impl_party(task_id))', t, t);
  end loop;
end $$;
alter table public.task_complaint_responses enable row level security;
revoke all on public.task_complaint_responses from anon, authenticated;
grant select on public.task_complaint_responses to authenticated;
drop policy if exists task_complaint_responses_party on public.task_complaint_responses;
create policy task_complaint_responses_party on public.task_complaint_responses for select to authenticated
  using (exists (select 1 from public.task_complaints c where c.id = complaint_id and public.impl_involved(c.task_id)));
drop policy if exists task_complaints_party on public.task_complaints;
create policy task_complaints_party on public.task_complaints for select to authenticated using (public.impl_involved(task_id));
drop policy if exists task_files_party on public.task_files;
create policy task_files_party on public.task_files for select to authenticated
  using (
    public.impl_party(task_id)
    or uploaded_by = auth.uid()
    or (linked_type in ('complaint', 'response') and public.impl_involved(task_id))
  );

alter table public.user_notifications enable row level security;
revoke all on public.user_notifications from anon, authenticated;
grant select on public.user_notifications to authenticated;
grant update (read_at) on public.user_notifications to authenticated;
drop policy if exists user_notifications_own on public.user_notifications;
create policy user_notifications_own on public.user_notifications for select to authenticated using (user_id = auth.uid());
drop policy if exists user_notifications_mark on public.user_notifications;
create policy user_notifications_mark on public.user_notifications for update to authenticated using (user_id = auth.uid()) with check (user_id = auth.uid());

-- Live bell: new notifications reach the open page (Realtime applies the policies above per subscriber).
do $$ begin
  if exists (select 1 from pg_publication where pubname = 'supabase_realtime')
     and not exists (select 1 from pg_publication_tables where pubname = 'supabase_realtime' and tablename = 'user_notifications') then
    alter publication supabase_realtime add table public.user_notifications;
  end if;
end $$;

-- ---------------------------------------------------------------------------------------------------------------
-- 4. Helpers.
-- ---------------------------------------------------------------------------------------------------------------
create or replace function public.impl_log(p_task uuid, p_actor uuid, p_role text, p_action text, p_milestone smallint, p_data jsonb default '{}'::jsonb)
  returns void language sql security definer set search_path = public as $$
    insert into public.task_events (task_id, actor_id, actor_role, action, milestone, data) values (p_task, p_actor, p_role, p_action, p_milestone, coalesce(p_data, '{}'::jsonb)) $$;

create or replace function public.impl_notify(p_task uuid, p_user uuid, p_kind text, p_data jsonb default '{}'::jsonb)
  returns void language sql security definer set search_path = public as $$
    insert into public.user_notifications (user_id, audience, task_id, kind, data)
    select p_user, case when p_user is null then 'admin' else 'user' end, p_task, p_kind, coalesce(p_data, '{}'::jsonb) $$;

-- Attach files the actor uploaded for this request to one record (each file once).
create or replace function public.impl_link_files(p_task uuid, p_actor uuid, p_role text, p_files jsonb, p_type text, p_id uuid, p_required boolean default false)
  returns integer language plpgsql security definer set search_path = public as $$
declare
  ids uuid[];
  linked integer;
begin
  select coalesce(array_agg(distinct value::uuid), '{}') into ids from jsonb_array_elements_text(coalesce(p_files, '[]'::jsonb));
  if array_length(ids, 1) > 10 then raise exception 'At most 10 attachments.' using errcode = '22023'; end if;
  if p_required and coalesce(array_length(ids, 1), 0) = 0 then raise exception 'Attach at least one file.' using errcode = '22023'; end if;
  if coalesce(array_length(ids, 1), 0) = 0 then return 0; end if;
  update public.task_files set linked_type = p_type, linked_id = p_id
    where id = any (ids) and task_id = p_task and linked_id is null and uploader_role = p_role
      and (uploaded_by = p_actor or (p_role = 'admin' and uploaded_by is null));
  get diagnostics linked = row_count;
  if linked <> array_length(ids, 1) then raise exception 'An attachment is missing or was already used.' using errcode = '22023'; end if;
  return linked;
end $$;

-- Sums of a kind's payments by status.
create or replace function public.impl_paid(p_task uuid, p_kind text, p_status text) returns numeric
  language sql stable security definer set search_path = public as $$
    select coalesce(sum(amount), 0) from public.task_payments where task_id = p_task and kind = p_kind and status = p_status $$;

-- Who must act next, per role, and a summary for lists (My requests, the vendor's dashboard, the admin console).
create or replace function public.impl_summary(p_task uuid) returns jsonb
  language plpgsql stable security definer set search_path = public as $$
declare
  a public.task_agreements;
  w public.task_workflows;
  r public.task_review_attempts;
  confirmed numeric;
  customer_next text;
  vendor_next text;
  open_complaints integer;
begin
  select * into a from public.task_agreements where task_id = p_task;
  if a.task_id is null then return null; end if;
  select * into w from public.task_workflows where task_id = p_task;
  select * into r from public.task_review_attempts where task_id = p_task order by attempt desc limit 1;
  confirmed := public.impl_paid(p_task, 'initial', 'confirmed') + public.impl_paid(p_task, 'remaining', 'confirmed');
  select count(*) into open_complaints from public.task_complaints where task_id = p_task and status not in ('resolved', 'closed');
  if w.status = 'active' then
    if w.milestone = 1 then
      if w.initial_status in ('awaiting', 'partial', 'disputed') then customer_next := 'pay_initial'; end if;
      if w.initial_status = 'submitted' then vendor_next := 'confirm_payment'; end if;
      if a.material_provider in ('customer', 'shared') and w.customer_materials_at is null then customer_next := coalesce(customer_next, 'provide_materials'); end if;
      if a.material_provider in ('customer', 'shared') and w.customer_materials_at is not null and w.vendor_received_materials_at is null then vendor_next := coalesce(vendor_next, 'materials_received'); end if;
      if a.material_provider in ('vendor', 'shared') and w.materials_ready_at is null then vendor_next := coalesce(vendor_next, 'prepare_materials'); end if;
    elsif w.milestone = 2 then
      vendor_next := case when w.execution_started_at is null then 'start_execution' else 'update_progress' end;
    elsif w.milestone = 3 then
      if r.status = 'awaiting_submission' then vendor_next := 'submit_review'; elsif r.status = 'pending' then customer_next := 'review_product'; end if;
    elsif w.milestone = 4 then
      if w.delivery_date is null then vendor_next := 'schedule_delivery';
      elsif w.dispatched_at is null and w.delivered_at is null then vendor_next := 'dispatch';
      elsif w.received_at is null then customer_next := 'confirm_received'; end if;
      if w.remaining_status in ('awaiting', 'partial', 'disputed') then customer_next := coalesce(customer_next, 'pay_remaining'); end if;
      if w.remaining_status = 'submitted' then vendor_next := coalesce(vendor_next, 'confirm_payment'); end if;
    end if;
  end if;
  return jsonb_build_object(
    'milestone', w.milestone, 'status', w.status, 'progress', w.progress,
    'total', a.total, 'initial_amount', a.initial_amount, 'remaining_amount', a.remaining_amount,
    'confirmed', confirmed, 'outstanding', greatest(a.total - confirmed, 0),
    'initial_status', w.initial_status, 'remaining_status', w.remaining_status,
    'customer_next', customer_next, 'vendor_next', vendor_next,
    'open_complaints', open_complaints, 'revision', w.revision, 'updated_at', w.updated_at);
end $$;

-- Lists: the summary of every request with an agreement the signed-in person is a party to.
create or replace function public.my_implementation_summaries() returns table (task_id uuid, summary jsonb)
  language sql stable security definer set search_path = public as $$
    select a.task_id, public.impl_summary(a.task_id) from public.task_agreements a where auth.uid() in (a.customer_id, a.vendor_id) $$;
revoke all on function public.my_implementation_summaries() from public;
grant execute on function public.my_implementation_summaries() to authenticated;

-- Move on when a milestone's conditions hold (called after every change; loops for chains of completions).
create or replace function public.impl_advance(p_task uuid) returns void
  language plpgsql security definer set search_path = public as $$
declare
  a public.task_agreements;
  w public.task_workflows;
  t public.freelance_tasks;
  materials_done boolean;
  initial_done boolean;
  remaining_done boolean;
begin
  select * into a from public.task_agreements where task_id = p_task;
  select * into w from public.task_workflows where task_id = p_task;
  select * into t from public.freelance_tasks where id = p_task;
  if w.status <> 'active' then return; end if;
  if w.milestone = 1 then
    initial_done := w.initial_status in ('not_required', 'confirmed', 'resolved');
    materials_done := case a.material_provider
      when 'vendor' then w.materials_ready_at is not null
      when 'customer' then w.customer_materials_at is not null and w.vendor_received_materials_at is not null
      else w.materials_ready_at is not null and w.customer_materials_at is not null and w.vendor_received_materials_at is not null end;
    if initial_done and materials_done then
      update public.task_milestones set status = 'completed', completed_at = now() where task_id = p_task and n = 1;
      update public.task_milestones set status = 'active', started_at = coalesce(started_at, now()) where task_id = p_task and n = 2;
      update public.task_workflows set milestone = 2 where task_id = p_task;
      perform public.impl_log(p_task, null, 'system', 'milestone_completed', 1::smallint);
      perform public.impl_notify(p_task, a.vendor_id, 'execution_can_start');
      perform public.impl_notify(p_task, a.customer_id, 'milestone_completed', jsonb_build_object('milestone', 1));
    end if;
  elsif w.milestone = 4 then
    remaining_done := w.remaining_status in ('not_required', 'confirmed', 'resolved');
    if w.received_at is not null and remaining_done then
      update public.task_milestones set status = 'completed', completed_at = now() where task_id = p_task and n = 4;
      update public.task_workflows set status = 'completed', completed_at = now() where task_id = p_task;
      update public.freelance_tasks set status = 'completed' where id = p_task;
      perform public.impl_log(p_task, null, 'system', 'completed', 4::smallint);
      perform public.impl_notify(p_task, a.customer_id, 'completed');
      perform public.impl_notify(p_task, a.vendor_id, 'completed');
    end if;
  end if;
end $$;

-- ---------------------------------------------------------------------------------------------------------------
-- 5. Accepting a bid: atomically reject the others, freeze the agreement and start the workflow (v2 bids).
-- ---------------------------------------------------------------------------------------------------------------
create or replace function public.accept_task_bid(bid uuid) returns void
  language plpgsql security definer set search_path = public as $$
#variable_conflict use_variable
declare
  b public.task_bids;
  t public.freelance_tasks;
  total numeric;
  initial numeric;
  methods jsonb;
begin
  select * into b from public.task_bids where id = bid;
  if b.id is null then raise exception 'Bid is not open' using errcode = 'P0002'; end if;
  -- Lock the request: two clicks or two tabs accept once.
  select * into t from public.freelance_tasks where id = b.task_id for update;
  if t.customer_id is distinct from auth.uid() then raise exception 'Not an open task of yours' using errcode = '42501'; end if;
  if t.awarded_bid_id = bid then return; end if; -- already accepted: nothing more to do
  if t.status <> 'published' or b.status <> 'submitted' then raise exception 'Bid is not open'; end if;

  update public.task_bids set status = 'rejected' where task_id = t.id and id <> bid and status = 'submitted';
  update public.task_bids set status = 'accepted' where id = bid;
  update public.freelance_tasks set status = 'awarded', awarded_bid_id = bid where id = t.id;

  if b.initial_payment_type is not null then
    total := public.bid_total(b);
    initial := public.bid_initial_amount(b);
    -- The payment details the customer will use, as they are now (later edits by the vendor do not change them).
    select coalesce(jsonb_agg(jsonb_build_object('id', m.id, 'kind', m.kind, 'label', m.label, 'bank_name', m.bank_name,
             'account_holder', m.account_holder, 'account_number', m.account_number, 'iban', m.iban,
             'instapay_mobile', m.instapay_mobile, 'instapay_ipa', m.instapay_ipa, 'preferred', m.is_preferred)
             order by m.is_preferred desc, m.created_at), '[]'::jsonb)
      into methods from public.vendor_payment_methods m where m.vendor_id = b.vendor_id and m.is_active;
    if total > 0 and jsonb_array_length(methods) = 0 then
      raise exception 'This vendor has no active payment method yet. Ask them in the chat to add one.' using errcode = '22023';
    end if;
    insert into public.task_agreements (task_id, bid_id, vendor_id, customer_id, total, initial_amount, remaining_amount, material_provider,
      material_days, implementation_days, delivery_days, design_version_id, bid_snapshot, spec_snapshot, payment_instructions)
    values (t.id, b.id, b.vendor_id, t.customer_id, total, initial, total - initial, b.material_provider,
      b.material_days, b.implementation_days, b.delivery_days, t.design_version_id, to_jsonb(b) || jsonb_build_object('status', 'accepted'), t.spec, methods);
    insert into public.task_workflows (task_id, initial_status, remaining_status)
    values (t.id, case when initial > 0 then 'awaiting' else 'not_required' end, case when total - initial > 0 then 'awaiting' else 'not_required' end);
    insert into public.task_milestones (task_id, n, kind, status, started_at) values
      (t.id, 1, 'initial_payment_materials', 'active', now()), (t.id, 2, 'execution', 'upcoming', null),
      (t.id, 3, 'review', 'upcoming', null), (t.id, 4, 'delivery', 'upcoming', null);
    perform public.impl_log(t.id, auth.uid(), 'customer', 'bid_accepted', 1::smallint, jsonb_build_object('bid', bid, 'total', total, 'initial', initial));
  else
    perform public.impl_log(t.id, auth.uid(), 'customer', 'bid_accepted', null, jsonb_build_object('bid', bid, 'legacy', true));
  end if;
  perform public.impl_notify(t.id, b.vendor_id, 'bid_accepted');
end $$;

-- The old coarse status changes stay for requests without an agreement (accepted before this workflow, or legacy
-- bids); a request with an agreement moves only through its milestones.
create or replace function public.advance_task(task uuid, next text) returns void
  language plpgsql security definer set search_path = public as $$
declare
  row public.freelance_tasks;
  vendor uuid;
begin
  select * into row from public.freelance_tasks where id = task for update;
  if row.id is null then raise exception 'Task not found'; end if;
  if exists (select 1 from public.task_agreements where task_id = task) then
    raise exception 'This request follows its implementation milestones.' using errcode = '42501';
  end if;
  select vendor_id into vendor from public.task_bids where id = row.awarded_bid_id;
  if next = 'cancelled' and row.customer_id = auth.uid() and row.status = 'published' then
    update public.freelance_tasks set status = 'cancelled' where id = task;
  elsif next = 'in_progress' and vendor = auth.uid() and row.status = 'awarded' then
    update public.freelance_tasks set status = 'in_progress' where id = task;
  elsif next = 'completed' and row.customer_id = auth.uid() and row.status = 'in_progress' then
    update public.freelance_tasks set status = 'completed' where id = task;
  else
    raise exception 'That status change is not allowed';
  end if;
end $$;

revoke all on function public.accept_task_bid(uuid) from public;
revoke all on function public.advance_task(uuid, text) from public;
grant execute on function public.accept_task_bid(uuid) to authenticated;
grant execute on function public.advance_task(uuid, text) to authenticated;

-- ---------------------------------------------------------------------------------------------------------------
-- 6. Milestone actions. p_role is what the backend vouches for ('admin' only with a valid admin session); the
--    customer / vendor roles are checked here against the agreement.
-- ---------------------------------------------------------------------------------------------------------------
create or replace function public.impl_act(p_task uuid, p_actor uuid, p_role text, p_action text, p_payload jsonb default '{}'::jsonb,
  p_key text default null, p_revision integer default null) returns jsonb
  language plpgsql security definer set search_path = public as $$
#variable_conflict use_variable
declare
  a public.task_agreements;
  w public.task_workflows;
  p public.task_payments;
  r public.task_review_attempts;
  pl jsonb := coalesce(p_payload, '{}'::jsonb);
  role text;
  v_id uuid;
  amount numeric;
  due numeric;
  method jsonb;
  kind text;
  note text := btrim(coalesce(pl ->> 'note', ''));
  done jsonb;
  result jsonb;
begin
  select * into a from public.task_agreements where task_id = p_task;
  if a.task_id is null then raise exception 'This request has no implementation agreement.' using errcode = 'P0002'; end if;
  -- One action at a time per request.
  select * into w from public.task_workflows where task_id = p_task for update;
  -- A retry with the same key (checked under the lock): the first answer, nothing done twice.
  if p_key is not null then
    select k.result into done from public.task_action_keys k where k.task_id = p_task and k.key = p_key;
    if done is not null then return done; end if;
  end if;
  if p_revision is not null and p_revision <> w.revision then
    raise exception 'The request changed meanwhile. Reload to see its latest state.' using errcode = '40001';
  end if;

  role := case
    when p_role = 'admin' then 'admin'
    when p_actor is not null and p_actor = a.customer_id then 'customer'
    when p_actor is not null and p_actor = a.vendor_id then 'vendor'
    else null end;
  if role is null or (p_role not in ('admin', 'party') and p_role <> role) then
    raise exception 'Only the customer, the hired vendor or an admin can act on this request.' using errcode = '42501';
  end if;
  if role <> 'admin' and w.status = 'paused' then
    raise exception 'An admin paused this request while a complaint is reviewed.' using errcode = 'P0001';
  end if;
  if w.status in ('completed', 'cancelled') and p_action not in ('admin_note') then
    raise exception 'This request is closed.' using errcode = 'P0001';
  end if;

  if role = 'customer' and p_action in ('pay_initial', 'pay_remaining') then
    kind := case p_action when 'pay_initial' then 'initial' else 'remaining' end;
    if kind = 'initial' and (w.milestone <> 1 or w.initial_status not in ('awaiting', 'partial', 'disputed')) then
      raise exception 'No initial payment is due now.' using errcode = 'P0001';
    end if;
    if kind = 'remaining' and (w.milestone <> 4 or w.remaining_status not in ('awaiting', 'partial', 'disputed')) then
      raise exception 'The remaining payment is due at delivery.' using errcode = 'P0001';
    end if;
    due := case kind when 'initial' then a.initial_amount else a.remaining_amount end - public.impl_paid(p_task, kind, 'confirmed');
    amount := round((pl ->> 'amount')::numeric, 2);
    if amount is null or amount <= 0 or amount > due then
      raise exception 'The amount must be more than 0 and at most %.', due using errcode = '22023';
    end if;
    select m.value into method from jsonb_array_elements(a.payment_instructions) as m(value) where m.value ->> 'id' = pl ->> 'method_id';
    if method is null then raise exception 'Choose one of the vendor''s payment methods.' using errcode = '22023'; end if;
    if char_length(btrim(coalesce(pl ->> 'reference', ''))) = 0 then raise exception 'Enter the transaction reference.' using errcode = '22023'; end if;
    begin
      insert into public.task_payments (task_id, kind, amount, method, reference, note, submitted_by)
      values (p_task, kind, amount, method, btrim(pl ->> 'reference'), note, p_actor) returning task_payments.id into v_id;
    exception when unique_violation then
      raise exception 'A payment is already waiting for the vendor''s confirmation.' using errcode = '23505';
    end;
    perform public.impl_link_files(p_task, p_actor, role, pl -> 'files', 'payment', v_id, true);
    if kind = 'initial' then update public.task_workflows set initial_status = 'submitted' where task_id = p_task;
    else update public.task_workflows set remaining_status = 'submitted' where task_id = p_task; end if;
    perform public.impl_notify(p_task, a.vendor_id, 'payment_submitted', jsonb_build_object('kind', kind, 'amount', amount));
    result := jsonb_build_object('payment', v_id);

  elsif p_action in ('confirm_payment', 'dispute_payment', 'resolve_payment') then
    if not (role = 'vendor' and p_action <> 'resolve_payment') and not (role = 'admin' and p_action = 'resolve_payment') then
      raise exception 'Only the vendor confirms receipt of a payment.' using errcode = '42501';
    end if;
    select * into p from public.task_payments where task_payments.id = (pl ->> 'payment_id')::uuid and task_id = p_task for update;
    if p.id is null then raise exception 'Payment not found.' using errcode = 'P0002'; end if;
    if p_action = 'resolve_payment' then
      -- The admin settles a disputed or waiting payment: confirmed, or voided (it did not arrive), with the reason.
      if p.status not in ('submitted', 'disputed') then raise exception 'This payment is already settled.' using errcode = 'P0001'; end if;
      if char_length(note) < 5 then raise exception 'Write the reason for the decision.' using errcode = '22023'; end if;
      update public.task_payments set status = case when pl ->> 'decision' = 'confirm' then 'confirmed' else 'voided' end,
        decided_by = null, decided_role = 'admin', decision_note = note, decided_at = now() where task_payments.id = p.id;
    else
      if p.status <> 'submitted' then raise exception 'This payment was already answered.' using errcode = 'P0001'; end if;
      if p_action = 'dispute_payment' and char_length(note) < 5 then raise exception 'Say what is wrong with the payment.' using errcode = '22023'; end if;
      update public.task_payments set status = case p_action when 'confirm_payment' then 'confirmed' else 'disputed' end,
        decided_by = p_actor, decided_role = 'vendor', decision_note = note, decided_at = now() where task_payments.id = p.id;
    end if;
    due := case p.kind when 'initial' then a.initial_amount else a.remaining_amount end - public.impl_paid(p_task, p.kind, 'confirmed');
    kind := case
      when due <= 0 then 'confirmed'
      when exists (select 1 from public.task_payments where task_payments.task_id = p_task and task_payments.kind = p.kind and task_payments.status = 'disputed'
                   and not exists (select 1 from public.task_payments q where q.task_id = p_task and q.kind = p.kind and q.submitted_at > task_payments.submitted_at)) then 'disputed'
      when public.impl_paid(p_task, p.kind, 'confirmed') > 0 then 'partial'
      else 'awaiting' end;
    if p.kind = 'initial' then update public.task_workflows set initial_status = kind where task_id = p_task;
    else update public.task_workflows set remaining_status = kind where task_id = p_task; end if;
    perform public.impl_notify(p_task, a.customer_id, case p_action when 'confirm_payment' then 'payment_confirmed' when 'dispute_payment' then 'payment_disputed' else 'payment_resolved' end,
      jsonb_build_object('kind', p.kind, 'amount', p.amount));
    if role = 'admin' then perform public.impl_notify(p_task, a.vendor_id, 'payment_resolved', jsonb_build_object('kind', p.kind, 'amount', p.amount)); end if;
    result := jsonb_build_object('payment', p.id, 'status', kind);

  elsif p_action in ('material_update', 'materials_ready') then
    if role <> 'vendor' then raise exception 'Only the vendor reports on the materials they prepare.' using errcode = '42501'; end if;
    if w.milestone <> 1 or a.material_provider = 'customer' then raise exception 'The vendor prepares no materials now.' using errcode = 'P0001'; end if;
    if p_action = 'materials_ready' and w.materials_ready_at is not null then raise exception 'Materials are already marked ready.' using errcode = 'P0001'; end if;
    insert into public.task_material_records (task_id, kind, note, created_by)
    values (p_task, case p_action when 'materials_ready' then 'vendor_ready' else 'vendor_update' end, note, p_actor) returning task_material_records.id into v_id;
    perform public.impl_link_files(p_task, p_actor, role, pl -> 'files', 'material', v_id, p_action = 'material_update');
    if p_action = 'materials_ready' then
      update public.task_workflows set materials_ready_at = now() where task_id = p_task;
      perform public.impl_notify(p_task, a.customer_id, 'materials_ready');
    end if;
    result := jsonb_build_object('record', v_id);

  elsif p_action = 'provide_materials' then
    if role <> 'customer' then raise exception 'Only the customer confirms the materials they provide.' using errcode = '42501'; end if;
    if w.milestone <> 1 or a.material_provider = 'vendor' or w.customer_materials_at is not null then raise exception 'No materials are expected from you now.' using errcode = 'P0001'; end if;
    insert into public.task_material_records (task_id, kind, note, created_by) values (p_task, 'customer_provided', note, p_actor) returning task_material_records.id into v_id;
    perform public.impl_link_files(p_task, p_actor, role, pl -> 'files', 'material', v_id);
    update public.task_workflows set customer_materials_at = now() where task_id = p_task;
    perform public.impl_notify(p_task, a.vendor_id, 'materials_provided');
    result := jsonb_build_object('record', v_id);

  elsif p_action = 'materials_received' then
    if role <> 'vendor' then raise exception 'Only the vendor confirms receiving the customer''s materials.' using errcode = '42501'; end if;
    if w.milestone <> 1 or w.customer_materials_at is null or w.vendor_received_materials_at is not null then raise exception 'No materials are waiting for your confirmation.' using errcode = 'P0001'; end if;
    insert into public.task_material_records (task_id, kind, note, created_by) values (p_task, 'vendor_received', note, p_actor) returning task_material_records.id into v_id;
    update public.task_workflows set vendor_received_materials_at = now() where task_id = p_task;
    perform public.impl_notify(p_task, a.customer_id, 'materials_received');
    result := jsonb_build_object('record', v_id);

  elsif p_action = 'start_execution' then
    if role <> 'vendor' then raise exception 'Only the vendor starts the work.' using errcode = '42501'; end if;
    if w.milestone <> 2 or w.execution_started_at is not null then raise exception 'The work cannot start now.' using errcode = 'P0001'; end if;
    update public.task_workflows set execution_started_at = now() where task_id = p_task;
    update public.freelance_tasks set status = 'in_progress' where freelance_tasks.id = p_task;
    perform public.impl_notify(p_task, a.customer_id, 'execution_started');
    result := '{}'::jsonb;

  elsif p_action = 'progress' then
    if role <> 'vendor' then raise exception 'Only the vendor posts progress.' using errcode = '42501'; end if;
    if w.milestone <> 2 or w.execution_started_at is null then raise exception 'Start the work before posting progress.' using errcode = 'P0001'; end if;
    amount := (pl ->> 'progress')::numeric;
    if amount is null or amount < 0 or amount > 100 or amount <> trunc(amount) then raise exception 'Progress is a whole percentage from 0 to 100.' using errcode = '22023'; end if;
    if char_length(note) = 0 and coalesce(jsonb_array_length(pl -> 'files'), 0) = 0 and amount = w.progress then
      raise exception 'Add a note, a file or a new percentage.' using errcode = '22023';
    end if;
    insert into public.task_progress_updates (task_id, progress, note, created_by) values (p_task, amount, note, p_actor) returning task_progress_updates.id into v_id;
    perform public.impl_link_files(p_task, p_actor, role, pl -> 'files', 'progress', v_id);
    update public.task_workflows set progress = amount where task_id = p_task;
    perform public.impl_notify(p_task, a.customer_id, 'progress', jsonb_build_object('progress', amount));
    result := jsonb_build_object('update', v_id);

  elsif p_action = 'ready_for_review' then
    if role <> 'vendor' then raise exception 'Only the vendor marks the product ready.' using errcode = '42501'; end if;
    if w.milestone <> 2 or w.execution_started_at is null then raise exception 'The work has not started.' using errcode = 'P0001'; end if;
    insert into public.task_review_attempts (task_id, attempt)
    values (p_task, coalesce((select max(attempt) from public.task_review_attempts where task_id = p_task), 0) + 1) returning task_review_attempts.id into v_id;
    update public.task_milestones set status = 'completed', completed_at = now() where task_id = p_task and n = 2;
    update public.task_milestones set status = 'active', started_at = coalesce(started_at, now()), completed_at = null where task_id = p_task and n = 3;
    update public.task_workflows set milestone = 3, progress = 100 where task_id = p_task;
    result := jsonb_build_object('attempt', v_id);

  elsif p_action = 'submit_review' then
    if role <> 'vendor' then raise exception 'Only the vendor submits the finished product.' using errcode = '42501'; end if;
    select * into r from public.task_review_attempts where task_id = p_task and status = 'awaiting_submission' for update;
    if w.milestone <> 3 or r.id is null then raise exception 'No review is waiting for your photos.' using errcode = 'P0001'; end if;
    update public.task_review_attempts set status = 'pending', vendor_note = note, submitted_at = now() where task_review_attempts.id = r.id;
    perform public.impl_link_files(p_task, p_actor, role, pl -> 'files', 'review', r.id, true);
    perform public.impl_notify(p_task, a.customer_id, 'review_required', jsonb_build_object('attempt', r.attempt));
    result := jsonb_build_object('attempt', r.id);

  elsif p_action in ('approve_product', 'request_corrections') then
    if role <> 'customer' then raise exception 'Only the customer reviews the product.' using errcode = '42501'; end if;
    select * into r from public.task_review_attempts where task_id = p_task and status = 'pending' for update;
    if w.milestone <> 3 or r.id is null then raise exception 'There is nothing to review now.' using errcode = 'P0001'; end if;
    if p_action = 'request_corrections' then
      if char_length(note) < 5 then raise exception 'Describe the corrections you need.' using errcode = '22023'; end if;
      update public.task_review_attempts set status = 'corrections', customer_note = note, decided_at = now() where task_review_attempts.id = r.id;
      perform public.impl_link_files(p_task, p_actor, role, pl -> 'files', 'review', r.id);
      -- Back to execution; the attempt and its evidence stay.
      update public.task_milestones set status = 'upcoming', completed_at = null where task_id = p_task and n = 3;
      update public.task_milestones set status = 'active', completed_at = null where task_id = p_task and n = 2;
      update public.task_workflows set milestone = 2 where task_id = p_task;
      perform public.impl_notify(p_task, a.vendor_id, 'corrections_requested', jsonb_build_object('attempt', r.attempt));
    else
      update public.task_review_attempts set status = 'approved', customer_note = note, decided_at = now() where task_review_attempts.id = r.id;
      update public.task_milestones set status = 'completed', completed_at = now() where task_id = p_task and n = 3;
      update public.task_milestones set status = 'active', started_at = coalesce(started_at, now()) where task_id = p_task and n = 4;
      update public.task_workflows set milestone = 4 where task_id = p_task;
      perform public.impl_notify(p_task, a.vendor_id, 'product_approved');
    end if;
    result := jsonb_build_object('attempt', r.id);

  elsif p_action = 'schedule_delivery' then
    if role <> 'vendor' then raise exception 'Only the vendor schedules delivery.' using errcode = '42501'; end if;
    if w.milestone <> 4 or w.dispatched_at is not null or w.delivered_at is not null then raise exception 'Delivery cannot be scheduled now.' using errcode = 'P0001'; end if;
    if (pl ->> 'delivery_date') is null or (pl ->> 'delivery_date')::date < current_date then raise exception 'Choose a delivery date from today on.' using errcode = '22023'; end if;
    insert into public.task_delivery_records (task_id, kind, delivery_date, arrangements, tracking, note, created_by)
    values (p_task, 'scheduled', (pl ->> 'delivery_date')::date, btrim(coalesce(pl ->> 'arrangements', '')), btrim(coalesce(pl ->> 'tracking', '')), note, p_actor)
    returning task_delivery_records.id into v_id;
    update public.task_workflows set delivery_date = (pl ->> 'delivery_date')::date, delivery_arrangements = btrim(coalesce(pl ->> 'arrangements', '')),
      delivery_tracking = btrim(coalesce(pl ->> 'tracking', '')) where task_id = p_task;
    perform public.impl_notify(p_task, a.customer_id, 'delivery_scheduled', jsonb_build_object('date', pl ->> 'delivery_date'));
    result := jsonb_build_object('record', v_id);

  elsif p_action in ('mark_dispatched', 'mark_delivered') then
    if role <> 'vendor' then raise exception 'Only the vendor updates the delivery.' using errcode = '42501'; end if;
    if w.milestone <> 4 or w.delivery_date is null then raise exception 'Schedule the delivery first.' using errcode = 'P0001'; end if;
    if (p_action = 'mark_dispatched' and (w.dispatched_at is not null or w.delivered_at is not null)) or (p_action = 'mark_delivered' and w.delivered_at is not null) then
      raise exception 'Already done.' using errcode = 'P0001';
    end if;
    insert into public.task_delivery_records (task_id, kind, tracking, note, created_by)
    values (p_task, case p_action when 'mark_dispatched' then 'dispatched' else 'delivered' end, btrim(coalesce(pl ->> 'tracking', '')), note, p_actor)
    returning task_delivery_records.id into v_id;
    perform public.impl_link_files(p_task, p_actor, role, pl -> 'files', 'delivery', v_id);
    if p_action = 'mark_dispatched' then update public.task_workflows set dispatched_at = now(), delivery_tracking = coalesce(nullif(btrim(coalesce(pl ->> 'tracking', '')), ''), delivery_tracking) where task_id = p_task;
    else update public.task_workflows set delivered_at = now(), dispatched_at = coalesce(dispatched_at, now()) where task_id = p_task; end if;
    perform public.impl_notify(p_task, a.customer_id, case p_action when 'mark_dispatched' then 'dispatched' else 'delivered' end);
    result := jsonb_build_object('record', v_id);

  elsif p_action = 'confirm_received' then
    if role <> 'customer' then raise exception 'Only the customer confirms receiving the product.' using errcode = '42501'; end if;
    if w.milestone <> 4 or (w.dispatched_at is null and w.delivered_at is null) or w.received_at is not null then raise exception 'The product is not on its way yet.' using errcode = 'P0001'; end if;
    insert into public.task_delivery_records (task_id, kind, note, created_by) values (p_task, 'received', note, p_actor) returning task_delivery_records.id into v_id;
    perform public.impl_link_files(p_task, p_actor, role, pl -> 'files', 'delivery', v_id);
    update public.task_workflows set received_at = now() where task_id = p_task;
    perform public.impl_notify(p_task, a.vendor_id, 'delivery_confirmed');
    result := jsonb_build_object('record', v_id);

  elsif p_action in ('pause', 'resume', 'cancel', 'resolve_payments', 'admin_note') then
    if role <> 'admin' then raise exception 'Only an admin can do that.' using errcode = '42501'; end if;
    if char_length(note) < 5 then raise exception 'Write the reason (it is kept in the request''s history).' using errcode = '22023'; end if;
    if p_action = 'pause' then
      if w.status <> 'active' then raise exception 'Only an active request can be paused.' using errcode = 'P0001'; end if;
      update public.task_workflows set status = 'paused', paused_reason = note where task_id = p_task;
    elsif p_action = 'resume' then
      if w.status <> 'paused' then raise exception 'The request is not paused.' using errcode = 'P0001'; end if;
      update public.task_workflows set status = 'active', paused_reason = null where task_id = p_task;
    elsif p_action = 'cancel' then
      update public.task_workflows set status = 'cancelled', cancel_reason = note where task_id = p_task;
      update public.freelance_tasks set status = 'cancelled' where freelance_tasks.id = p_task;
    elsif p_action = 'resolve_payments' then
      -- The admin formally settles what is still owed (agreed between the parties outside the platform, or waived).
      if w.milestone <> 4 then raise exception 'Payments are settled at delivery.' using errcode = 'P0001'; end if;
      if exists (select 1 from public.task_payments where task_id = p_task and status = 'submitted') then raise exception 'Answer the waiting payment first.' using errcode = 'P0001'; end if;
      update public.task_workflows set remaining_status = case when remaining_status = 'not_required' then remaining_status else 'resolved' end,
        initial_status = case when initial_status in ('not_required', 'confirmed') then initial_status else 'resolved' end where task_id = p_task;
    end if;
    if p_action <> 'admin_note' then
      perform public.impl_notify(p_task, a.customer_id, 'admin_' || p_action, jsonb_build_object('reason', note));
      perform public.impl_notify(p_task, a.vendor_id, 'admin_' || p_action, jsonb_build_object('reason', note));
    end if;
    result := '{}'::jsonb;

  else
    raise exception 'Unknown action.' using errcode = '22023';
  end if;

  update public.task_workflows set revision = revision + 1, updated_at = now() where task_id = p_task;
  perform public.impl_log(p_task, p_actor, role, p_action, w.milestone,
    jsonb_strip_nulls(jsonb_build_object('note', nullif(note, ''), 'amount', pl -> 'amount', 'progress', pl -> 'progress', 'delivery_date', pl -> 'delivery_date',
      'payment', pl -> 'payment_id', 'decision', pl -> 'decision', 'files', pl -> 'files', 'result', result)));
  perform public.impl_advance(p_task);
  result := result || jsonb_build_object('summary', public.impl_summary(p_task));
  if p_key is not null then
    insert into public.task_action_keys (task_id, key, action, result) values (p_task, p_key, p_action, result);
  end if;
  return result;
end $$;

-- ---------------------------------------------------------------------------------------------------------------
-- 7. Complaints. The customer or a vendor on the request (a bid, a chat, the exclusive vendor, or the hired vendor)
--    opens one at any step; both answer with evidence; the admin reviews, asks for a response, resolves or closes it,
--    and may pause, resume or cancel the workflow (impl_act) when there is an agreement.
-- ---------------------------------------------------------------------------------------------------------------
create or replace function public.impl_complain(p_task uuid, p_actor uuid, p_category text, p_description text, p_files jsonb default '[]'::jsonb, p_key text default null)
  returns jsonb language plpgsql security definer set search_path = public as $$
#variable_conflict use_variable
declare
  t public.freelance_tasks;
  a public.task_agreements;
  w public.task_workflows;
  role text;
  v_id uuid;
  done jsonb;
  other uuid;
  n smallint;
begin
  select * into t from public.freelance_tasks where id = p_task for update;
  if t.id is null then raise exception 'Request not found.' using errcode = 'P0002'; end if;
  select * into a from public.task_agreements where task_id = p_task;
  select * into w from public.task_workflows where task_id = p_task;
  if p_key is not null then
    select k.result into done from public.task_action_keys k where k.task_id = p_task and k.key = p_key;
    if done is not null then return done; end if;
  end if;
  role := case
    when p_actor = t.customer_id then 'customer'
    when a.vendor_id is not null and p_actor = a.vendor_id then 'vendor'
    when t.exclusive_vendor_id is not null and p_actor = t.exclusive_vendor_id then 'vendor'
    when exists (select 1 from public.task_bids b where b.task_id = p_task and b.vendor_id = p_actor) then 'vendor'
    when exists (select 1 from public.task_messages m where m.task_id = p_task and m.vendor_id = p_actor) then 'vendor'
  end;
  if role is null then raise exception 'Only the customer or a vendor on this request can raise a complaint.' using errcode = '42501'; end if;
  n := coalesce(w.milestone, 0);
  insert into public.task_complaints (task_id, milestone, category, description, raised_by, raised_role)
  values (p_task, n, p_category, btrim(p_description), p_actor, role) returning task_complaints.id into v_id;
  perform public.impl_link_files(p_task, p_actor, role, p_files, 'complaint', v_id);
  perform public.impl_log(p_task, p_actor, role, 'complaint_opened', nullif(n, 0), jsonb_build_object('complaint', v_id, 'category', p_category));
  perform public.impl_notify(p_task, null, 'complaint_opened', jsonb_build_object('complaint', v_id, 'category', p_category, 'by', role));
  other := case when role = 'customer' then coalesce(a.vendor_id, t.exclusive_vendor_id) else t.customer_id end;
  if other is not null then
    perform public.impl_notify(p_task, other, 'complaint_opened', jsonb_build_object('complaint', v_id, 'category', p_category));
  end if;
  if p_key is not null then insert into public.task_action_keys (task_id, key, action, result) values (p_task, p_key, 'complain', jsonb_build_object('complaint', v_id)); end if;
  return jsonb_build_object('complaint', v_id);
end $$;

create or replace function public.impl_respond(p_complaint uuid, p_actor uuid, p_role text, p_body text, p_status text default null, p_files jsonb default '[]'::jsonb)
  returns jsonb language plpgsql security definer set search_path = public as $$
#variable_conflict use_variable
declare
  c public.task_complaints;
  t public.freelance_tasks;
  a public.task_agreements;
  role text;
  v_id uuid;
  next text;
  vendor uuid;
begin
  select * into c from public.task_complaints where task_complaints.id = p_complaint for update;
  if c.id is null then raise exception 'Complaint not found.' using errcode = 'P0002'; end if;
  select * into t from public.freelance_tasks where id = c.task_id;
  select * into a from public.task_agreements where task_id = c.task_id;
  vendor := coalesce(a.vendor_id, t.exclusive_vendor_id, case when c.raised_role = 'vendor' then c.raised_by end);
  role := case
    when p_role = 'admin' then 'admin'
    when p_actor = t.customer_id then 'customer'
    when vendor is not null and p_actor = vendor then 'vendor'
    when exists (select 1 from public.task_bids b where b.task_id = c.task_id and b.vendor_id = p_actor) then 'vendor'
    when exists (select 1 from public.task_messages m where m.task_id = c.task_id and m.vendor_id = p_actor) then 'vendor'
  end;
  if role is null or (p_role not in ('admin', 'party') and p_role <> role) then raise exception 'Only the parties and an admin can answer this complaint.' using errcode = '42501'; end if;
  if c.status = 'closed' then raise exception 'This complaint is closed.' using errcode = 'P0001'; end if;
  if p_status is not null and role <> 'admin' then raise exception 'Only an admin changes a complaint''s status.' using errcode = '42501'; end if;
  if role = 'admin' and p_status in ('resolved', 'closed') and char_length(btrim(p_body)) < 5 then
    raise exception 'Write the decision (it is kept with the complaint).' using errcode = '22023';
  end if;
  -- A party answering a request for their response sends the complaint back to review.
  next := coalesce(p_status, case when role <> 'admin' and c.status = 'awaiting_response' then 'under_review' end);
  insert into public.task_complaint_responses (complaint_id, author_id, author_role, body, status_change)
  values (c.id, case when role = 'admin' then null else p_actor end, role, btrim(p_body), next) returning task_complaint_responses.id into v_id;
  perform public.impl_link_files(c.task_id, p_actor, role, p_files, 'response', v_id);
  if next is not null then update public.task_complaints set status = next, updated_at = now() where task_complaints.id = c.id;
  else update public.task_complaints set updated_at = now() where task_complaints.id = c.id; end if;
  perform public.impl_log(c.task_id, case when role = 'admin' then null else p_actor end, role, 'complaint_response', nullif(c.milestone, 0),
    jsonb_strip_nulls(jsonb_build_object('complaint', c.id, 'status', next)));
  if role <> 'customer' then perform public.impl_notify(c.task_id, t.customer_id, 'complaint_updated', jsonb_build_object('complaint', c.id, 'status', coalesce(next, c.status))); end if;
  if role <> 'vendor' and vendor is not null then perform public.impl_notify(c.task_id, vendor, 'complaint_updated', jsonb_build_object('complaint', c.id, 'status', coalesce(next, c.status))); end if;
  if role <> 'admin' then perform public.impl_notify(c.task_id, null, 'complaint_updated', jsonb_build_object('complaint', c.id, 'by', role)); end if;
  return jsonb_build_object('response', v_id, 'status', coalesce(next, c.status));
end $$;

-- Only the backend (service role) runs these: it authenticates the person and vouches for admin sessions.
revoke all on function public.impl_act(uuid, uuid, text, text, jsonb, text, integer) from public, anon, authenticated;
revoke all on function public.impl_complain(uuid, uuid, text, text, jsonb, text) from public, anon, authenticated;
revoke all on function public.impl_respond(uuid, uuid, text, text, text, jsonb) from public, anon, authenticated;
revoke all on function public.impl_link_files(uuid, uuid, text, jsonb, text, uuid, boolean) from public, anon, authenticated;
revoke all on function public.impl_advance(uuid) from public, anon, authenticated;
revoke all on function public.impl_log(uuid, uuid, text, text, smallint, jsonb) from public, anon, authenticated;
revoke all on function public.impl_notify(uuid, uuid, text, jsonb) from public, anon, authenticated;
revoke all on function public.impl_summary(uuid) from public, anon, authenticated;
do $$ begin
  if exists (select 1 from pg_roles where rolname = 'service_role') then
    grant execute on function public.impl_act(uuid, uuid, text, text, jsonb, text, integer), public.impl_complain(uuid, uuid, text, text, jsonb, text),
      public.impl_respond(uuid, uuid, text, text, text, jsonb), public.impl_summary(uuid) to service_role;
  end if;
end $$;

insert into public.schema_versions (name) values ('implementation_v1') on conflict do nothing;
notify pgrst, 'reload schema';
