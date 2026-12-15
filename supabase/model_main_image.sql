-- The picture a vendor picks for a listing: first in the model lists and on the product page. thumbnail_url is a
-- render that every save replaces, so the choice has its own column (null: the render shows, as before).
-- Safe to run more than once.
alter table public.models add column if not exists main_image_url text;
grant update (main_image_url) on public.models to authenticated;

notify pgrst, 'reload schema';
