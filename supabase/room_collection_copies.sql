-- A customer's private copy of a room collection: exactly one per (user, original collection).
-- The backend claims the row first (insert … on conflict do nothing), then makes the floor plan and the room design and
-- records them here, so double clicks and concurrent requests never make a second copy. An admin's later publish
-- never touches a copy. Run once in the Supabase SQL editor after room_collections.sql and designs.sql (safe to re-run).

create table if not exists public.room_collection_copies (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users (id) on delete cascade,
  source_collection_id uuid not null references public.room_collections (id) on delete cascade,
  -- The collection version the copy was made from (kept when the admin publishes a newer one).
  source_version_id uuid references public.room_collection_versions (id) on delete set null,
  plan_id uuid references public.floor_plans (id) on delete set null,
  design_id uuid references public.designs (id) on delete set null,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (user_id, source_collection_id)
);
create index if not exists room_collection_copies_plan on public.room_collection_copies (plan_id);

alter table public.room_collection_copies enable row level security;
grant select on public.room_collection_copies to authenticated;
drop policy if exists room_collection_copies_own on public.room_collection_copies;
create policy room_collection_copies_own on public.room_collection_copies for select using (user_id = auth.uid());
-- Writes only through the backend (service key).

-- Existing copies, made before this table: room designs whose first version says “From the collection “<name>””, matched
-- to the collection of that name (only when one collection has it). Several copies of one collection: the most recently
-- updated becomes the active copy; the others stay in the customer's My designs untouched (nothing is deleted).
with made as (
  select d.id as design_id, d.owner_id, d.plan_id, d.updated_at,
         substring(v.note from '^From the collection “(.*)”$') as name
  from public.designs d
  join public.design_versions v on v.design_id = d.id and v.number = 1
  where d.kind = 'room' and d.deleted_at is null and d.plan_id is not null
    and v.note like 'From the collection “%”'
), named as (
  select c.name, min(c.id::text)::uuid as collection_id
  from public.room_collections c
  where c.deleted_at is null
  group by c.name
  having count(*) = 1
), ranked as (
  select m.*, n.collection_id,
         row_number() over (partition by m.owner_id, n.collection_id order by m.updated_at desc) as rank
  from made m join named n on n.name = m.name
)
insert into public.room_collection_copies (user_id, source_collection_id, plan_id, design_id, created_at, updated_at)
select r.owner_id, r.collection_id, r.plan_id, r.design_id, r.updated_at, r.updated_at
from ranked r
where r.rank = 1
on conflict (user_id, source_collection_id) do nothing;

-- Copies open in the planner as a room set (short gallery walls, no catalogue panel): geometry.room_set.
update public.floor_plans p
set geometry = jsonb_set(coalesce(p.geometry, '{}'::jsonb), '{room_set}', 'true'::jsonb)
from public.room_collection_copies k
where k.plan_id = p.id and coalesce(p.geometry ->> 'room_set', '') <> 'true';
