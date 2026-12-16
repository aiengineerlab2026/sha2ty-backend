-- Complaints at any request step: the customer or an involved vendor (bid, chat, exclusive, hired).
-- Text is required; attachments are optional. Admin lists them on /admin/complaints.
-- Run after implementation.sql. Safe to run more than once. The same changes live in implementation.sql.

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

alter table public.task_complaints drop constraint if exists task_complaints_task_id_fkey;
alter table public.task_complaints add constraint task_complaints_task_id_fkey
  foreign key (task_id) references public.freelance_tasks (id) on delete restrict;
alter table public.task_complaints drop constraint if exists task_complaints_milestone_check;
alter table public.task_complaints add constraint task_complaints_milestone_check check (milestone between 0 and 4);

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

-- Function bodies match implementation.sql §7.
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

revoke all on function public.impl_complain(uuid, uuid, text, text, jsonb, text) from public, anon, authenticated;
revoke all on function public.impl_respond(uuid, uuid, text, text, text, jsonb) from public, anon, authenticated;
do $$ begin
  if exists (select 1 from pg_roles where rolname = 'service_role') then
    grant execute on function public.impl_complain(uuid, uuid, text, text, jsonb, text),
      public.impl_respond(uuid, uuid, text, text, text, jsonb) to service_role;
  end if;
end $$;

insert into public.schema_versions (name) values ('complaints_any_step') on conflict do nothing;
notify pgrst, 'reload schema';
