-- The parts of Supabase the migrations rely on, for running them against a plain Postgres in tests:
-- the roles, auth.users and auth.uid() (from the request's JWT claim, as PostgREST sets it), and the tables the
-- request migrations build on (only the columns they use).
do $$ begin
  if not exists (select 1 from pg_roles where rolname = 'anon') then create role anon nologin; end if;
  if not exists (select 1 from pg_roles where rolname = 'authenticated') then create role authenticated nologin; end if;
  if not exists (select 1 from pg_roles where rolname = 'service_role') then create role service_role nologin bypassrls; end if;
end $$;
create extension if not exists pgcrypto;
create schema if not exists auth;
create table if not exists auth.users (id uuid primary key, email text);
create or replace function auth.uid() returns uuid language sql stable as $$
  select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
grant usage on schema auth to anon, authenticated, service_role;
grant usage on schema public to anon, authenticated, service_role;
grant execute on function auth.uid() to anon, authenticated, service_role;
alter default privileges in schema public grant all on tables to anon, authenticated, service_role;
alter default privileges in schema public grant all on functions to anon, authenticated, service_role;

create table public.vendors (
  id uuid primary key references auth.users (id) on delete cascade,
  name text not null, location text not null default '', logo_url text,
  status text not null default 'approved',
  created_at timestamptz not null default now(), updated_at timestamptz not null default now()
);
create or replace function public.vendor_approved(v uuid) returns boolean
  language sql stable security definer set search_path = public as $$ select exists (select 1 from public.vendors where id = v and status = 'approved') $$;
create table public.floor_plans (id uuid primary key default gen_random_uuid());
create table public.designs (id uuid primary key default gen_random_uuid());
create table public.design_versions (id uuid primary key default gen_random_uuid());
grant select on public.vendors to anon, authenticated;
