-- Vendor banner image (beside the existing logo) and Vodafone Cash as a third payment method.
-- Run after implementation.sql and vendor_approval.sql. Safe to run again.

alter table public.vendors add column if not exists banner_url text;
grant insert (banner_url), update (banner_url) on public.vendors to authenticated;

-- ponytail: Vodafone Cash keeps its wallet number in instapay_mobile (the mobile column), so accept_task_bid's frozen
-- payment_instructions already carry it. Rename the column to wallet_mobile if a fourth mobile wallet ever arrives.
alter table public.vendor_payment_methods drop constraint if exists vendor_payment_methods_kind_check;
alter table public.vendor_payment_methods add constraint vendor_payment_methods_kind_check
  check (kind in ('bank_transfer', 'instapay', 'vodafone_cash'));
alter table public.vendor_payment_methods drop constraint if exists payment_method_complete;
alter table public.vendor_payment_methods add constraint payment_method_complete check (
  (kind = 'bank_transfer' and bank_name is not null and account_holder is not null and (account_number is not null or iban is not null)
    and instapay_mobile is null and instapay_ipa is null)
  or (kind = 'instapay' and (instapay_mobile is not null or instapay_ipa is not null)
    and bank_name is null and account_number is null and iban is null)
  or (kind = 'vodafone_cash' and instapay_mobile ~ '^(\+20|0)10[0-9]{8}$'
    and instapay_ipa is null and bank_name is null and account_holder is null and account_number is null and iban is null)
);

notify pgrst, 'reload schema';
