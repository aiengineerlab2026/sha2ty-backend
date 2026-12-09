-- Room photo → furniture models (after room_collections.sql). A job is one upload (a furnished room photo, or several
-- furniture photos); its analysis (objects, sizes, estimated places) is reviewed before anything is generated. Each
-- item is one unique piece of furniture (identical pieces share one item and one model), generated through the
-- normal single-photo pipeline. Photos and cut-outs are private (served through signed links).
-- Run once in the Supabase SQL editor.

alter table public.room_generation_jobs add column if not exists method text not null default 'room_photo'
  check (method in ('room_photo', 'furniture_photos'));
alter table public.room_generation_jobs add column if not exists photo_key text;
-- How many items may generate at the same time (the rest wait in the queue).
alter table public.room_generation_jobs add column if not exists concurrency integer not null default 2 check (concurrency between 1 and 6);

alter table public.room_generation_items add column if not exists label text not null default '';
-- The generator's task while it runs (polled through the existing /api/vendor/tasks endpoint).
alter table public.room_generation_items add column if not exists task_id text;
-- The objects (instances) this item makes, from the job's analysis.
alter table public.room_generation_items add column if not exists object_ids jsonb not null default '[]'::jsonb;
-- The finished model: its file, parts and checks (the model row it was saved as is model_id).
alter table public.room_generation_items add column if not exists result jsonb;
alter table public.room_generation_items add column if not exists created_at timestamptz not null default now();

create index if not exists room_generation_jobs_collection_idx on public.room_generation_jobs (collection_id, created_at desc);
create index if not exists room_generation_items_job_idx on public.room_generation_items (job_id);
