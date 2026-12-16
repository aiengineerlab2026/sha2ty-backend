-- What an admin-added vendor makes (room types and catalogue furniture types). Safe to run again.

alter table public.vendors add column if not exists work_types text[] not null default '{}';
grant update (work_types) on public.vendors to authenticated;

notify pgrst, 'reload schema';
