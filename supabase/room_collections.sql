-- Room Collections (أطقم الغرف): furnished rooms of independent furniture models (requirements.md).
-- A collection's room is a floor plan the creator edits in the planner (plan_id); each saved arrangement is an
-- immutable version holding the plan snapshot (the scene: geometry + placed furniture instances).
-- Run once in the Supabase SQL editor. The backend reads and writes with the service key and checks ownership.

create table if not exists public.room_collections (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users (id) on delete cascade,
  -- Set when a vendor made it (its public collections are theirs); null for customers' private ones.
  vendor_id uuid references public.vendors (id) on delete set null,
  -- admin: made in the admin panel (a platform collection).
  made_by text not null default 'customer' check (made_by in ('customer', 'vendor', 'admin')),
  visibility text not null default 'private' check (visibility in ('private', 'public')),
  status text not null default 'draft' check (status in ('draft', 'published')),
  room_type text not null default 'living_room' check (room_type ~ '^[a-z_]{2,40}$'),
  name text not null check (char_length(name) between 1 and 200),
  description text not null default '' check (char_length(description) <= 4000),
  reference_images jsonb not null default '[]'::jsonb,
  thumbnail_url text,
  room jsonb not null default '{}'::jsonb,
  plan_id uuid references public.floor_plans (id) on delete set null,
  source_collection_id uuid references public.room_collections (id) on delete set null,
  current_version_id uuid,
  published_version_id uuid,
  version_count integer not null default 0,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  deleted_at timestamptz
);

create table if not exists public.room_collection_versions (
  id uuid primary key default gen_random_uuid(),
  collection_id uuid not null references public.room_collections (id) on delete cascade,
  number integer not null check (number > 0),
  scene jsonb not null,
  note text not null default '' check (char_length(note) <= 500),
  created_by uuid not null references auth.users (id) on delete cascade,
  created_at timestamptz not null default now(),
  unique (collection_id, number)
);

alter table public.room_collections drop constraint if exists room_collections_current_fk;
alter table public.room_collections add constraint room_collections_current_fk
  foreign key (current_version_id) references public.room_collection_versions (id) on delete set null;
alter table public.room_collections drop constraint if exists room_collections_published_fk;
alter table public.room_collections add constraint room_collections_published_fk
  foreign key (published_version_id) references public.room_collection_versions (id) on delete set null;

create index if not exists room_collections_public_idx on public.room_collections (room_type, updated_at desc)
  where visibility = 'public' and status = 'published' and deleted_at is null;
create index if not exists room_collections_owner_idx on public.room_collections (owner_id, updated_at desc) where deleted_at is null;
create index if not exists room_collection_versions_idx on public.room_collection_versions (collection_id, number desc);

alter table public.room_collections enable row level security;
alter table public.room_collection_versions enable row level security;
grant select on public.room_collections, public.room_collection_versions to anon, authenticated;

-- Published public collections (and their published version) are readable by anyone; the rest only by the owner.
drop policy if exists room_collections_read on public.room_collections;
create policy room_collections_read on public.room_collections for select
  using (deleted_at is null and ((visibility = 'public' and status = 'published') or owner_id = auth.uid()));
drop policy if exists room_collection_versions_read on public.room_collection_versions;
create policy room_collection_versions_read on public.room_collection_versions for select
  using (exists (
    select 1 from public.room_collections c where c.id = collection_id and c.deleted_at is null
      and (c.owner_id = auth.uid() or (c.visibility = 'public' and c.status = 'published' and c.published_version_id = room_collection_versions.id))
  ));
-- Writes only through the backend (service key): no insert / update / delete policies for clients.

-- Phase 7: a room photo turned into furniture models. One parent job per upload, one child per unique item; the
-- idempotency key stops a retry from generating (and charging) twice.
create table if not exists public.room_generation_jobs (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users (id) on delete cascade,
  collection_id uuid references public.room_collections (id) on delete cascade,
  status text not null default 'analysing' check (status in ('analysing', 'review', 'generating', 'done', 'failed', 'cancelled')),
  analysis jsonb,
  error text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create table if not exists public.room_generation_items (
  id uuid primary key default gen_random_uuid(),
  job_id uuid not null references public.room_generation_jobs (id) on delete cascade,
  object_id text not null,
  idempotency_key text not null unique,
  status text not null default 'queued' check (status in ('queued', 'generating', 'validating', 'done', 'failed', 'cancelled')),
  attempts integer not null default 0,
  model_id uuid,
  error text,
  updated_at timestamptz not null default now(),
  unique (job_id, object_id)
);
alter table public.room_generation_jobs enable row level security;
alter table public.room_generation_items enable row level security;
drop policy if exists room_generation_jobs_own on public.room_generation_jobs;
create policy room_generation_jobs_own on public.room_generation_jobs for select using (owner_id = auth.uid());
drop policy if exists room_generation_items_own on public.room_generation_items;
create policy room_generation_items_own on public.room_generation_items for select
  using (exists (select 1 from public.room_generation_jobs j where j.id = job_id and j.owner_id = auth.uid()));
grant select on public.room_generation_jobs, public.room_generation_items to authenticated;
