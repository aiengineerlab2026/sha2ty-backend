-- A room request's room: whoever can see the request (its customer, approved vendors while it is published, vendors who
-- bid) can read the plan it was made from, so vendors see the whole room and each piece alone (RequestRoom.tsx).
-- Read only: floor_plans_own still keeps writes to the owner. The subquery runs under the caller's own freelance_tasks
-- policy, so this follows request visibility exactly. Safe to run again.
drop policy if exists floor_plans_request_read on public.floor_plans;
create policy floor_plans_request_read on public.floor_plans
  for select to authenticated
  using (exists (select 1 from public.freelance_tasks t where t.plan_id = floor_plans.id));
