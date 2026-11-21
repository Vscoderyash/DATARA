-- DATARA shared storage schema for Supabase (PostgreSQL)
create table if not exists public.records (
  id text primary key,
  title text not null,
  summary text not null default '',
  url text not null default '',
  source text not null default '',
  category text not null default '',
  published text not null default '',
  collected_at timestamptz not null default now(),
  quality_score integer not null default 0,
  content_hash text not null default '',
  tags jsonb not null default '[]'::jsonb
);
create index if not exists records_collected_at_idx on public.records (collected_at desc);
create index if not exists records_quality_score_idx on public.records (quality_score desc);
create index if not exists records_category_idx on public.records (category);
create index if not exists records_source_idx on public.records (source);
create index if not exists records_title_trgm_idx on public.records using gin (title gin_trgm_ops);
create index if not exists records_summary_trgm_idx on public.records using gin (summary gin_trgm_ops);
create extension if not exists pg_trgm;
-- The API uses the service-role key server-side. Do not expose it to browser code.
-- Keep direct client access disabled unless explicit RLS policies are designed.
alter table public.records enable row level security;
