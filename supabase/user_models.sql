-- Customers' private models: a photo of their own furniture turned into 3D in the app (same generation as vendors,
-- counted against the same per-account tries). Only the owner sees or changes them; they are never in the catalogue
-- and are used in the owner's own planner and AR. Files live in the cads bucket under the owner's folder.
-- Safe to run more than once.

create table if not exists public.user_models (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null default auth.uid() references auth.users (id) on delete cascade,
  title text not null default '' check (length(title) <= 200),
  description text not null default '' check (length(description) <= 4000),
  category text not null default 'furniture' check (category ~ '^[a-z_]{2,40}$'),
  width_m numeric check (width_m > 0 and width_m <= 50),
  height_m numeric check (height_m > 0 and height_m <= 50),
  depth_m numeric check (depth_m > 0 and depth_m <= 50),
  glb_url text,
  source_glb_url text,
  source_image_url text,
  components jsonb,
  status text not null default 'generating' check (status in ('generating', 'draft', 'ready', 'failed')),
  error text,
  created_at timestamptz not null default now()
);

-- Edited in the app's parts editor (same as a vendor model): the material edits, a thumbnail and a save counter.
alter table public.user_models add column if not exists material_edits jsonb;
alter table public.user_models add column if not exists thumbnail_url text;
alter table public.user_models add column if not exists version integer not null default 1;

-- The same form as a vendor's model (components/vendor/ModelForm.tsx): price, shape, woods, how it was made and
-- variant photos. Private still: none of this lists the model anywhere.
alter table public.user_models add column if not exists price numeric check (price >= 0);
alter table public.user_models add column if not exists price_unit text not null default 'item' check (price_unit in ('item', 'm2'));
alter table public.user_models add column if not exists shape text not null default 'straight';
alter table public.user_models drop constraint if exists user_models_shape_check;
alter table public.user_models add constraint user_models_shape_check check (shape in ('straight', 'l_left', 'l_right'));
alter table public.user_models add column if not exists length2_m numeric check (length2_m > 0 and length2_m <= 50);
alter table public.user_models add column if not exists woods uuid[] check (array_length(woods, 1) <= 100);
alter table public.user_models add column if not exists source text check (source in ('photo', 'upload', 'none'));
alter table public.user_models add column if not exists provider text check (provider in ('meshy', 'astra', 'sol'));
alter table public.user_models add column if not exists variant_urls text[] not null default '{}' check (array_length(variant_urls, 1) <= 20);

create index if not exists user_models_owner_idx on public.user_models (owner_id, created_at desc);

alter table public.user_models enable row level security;
grant select, insert, update, delete on public.user_models to authenticated;

drop policy if exists user_models_own on public.user_models;
create policy user_models_own on public.user_models
  for all to authenticated
  using (owner_id = auth.uid())
  with check (owner_id = auth.uid());

notify pgrst, 'reload schema';
