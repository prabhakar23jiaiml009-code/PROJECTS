import { createClient } from '@supabase/supabase-js';

const supabaseUrl = 'https://qzhlgjxwjrdbsmofrkjy.supabase.co';
const supabaseAnonKey = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InF6aGxnanh3anJkYnNtb2Zya2p5Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTM2NjE4ODAsImV4cCI6MjEwOTIzNzg4MH0.UEbW6aVIxN0E3NA4olPZwsxvxmXGOKiZgdzGT3-W4ss'; 

export const supabase = createClient(supabaseUrl, supabaseAnonKey);