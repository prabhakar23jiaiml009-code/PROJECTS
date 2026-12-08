'use client';

import React, { useState, useEffect } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { supabase } from '../lib/supabase';

export default function Home() {
  const router = useRouter();
  const [currentServing, setCurrentServing] = useState<number | null>(null);
  const [patientName, setPatientName] = useState<string>('');
  const [waitingCount, setWaitingCount] = useState<number>(0);
  const [showPasswordModal, setShowPasswordModal] = useState<boolean>(false);
  const [password, setPassword] = useState<string>('');
  const [errorMsg, setErrorMsg] = useState<string>('');

  const fetchLiveStatus = async () => {
    let { data: active } = await supabase
      .from('queue')
      .select('*')
      .eq('status', 'in_progress')
      .order('token_number', { ascending: true })
      .limit(1);

    if (!active || active.length === 0) {
      const { data: firstWaiting } = await supabase
        .from('queue')
        .select('*')
        .eq('status', 'waiting')
        .order('token_number', { ascending: true })
        .limit(1);

      if (firstWaiting && firstWaiting.length > 0) {
        active = firstWaiting;
      }
    }

    if (active && active.length > 0) {
      setCurrentServing(active[0].token_number);
      setPatientName(active[0].patient_name);
    } else {
      setCurrentServing(null);
      setPatientName('');
    }

    const { count } = await supabase
      .from('queue')
      .select('*', { count: 'exact', head: true })
      .eq('status', 'waiting');

    setWaitingCount(count || 0);
  };

  useEffect(() => {
    fetchLiveStatus();
    const channel = supabase
      .channel('public:patient_live')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'queue' }, () => {
        fetchLiveStatus();
      })
      .subscribe();

    return () => {
      supabase.removeChannel(channel);
    };
  }, []);

  const handleDoctorAccess = (e: React.FormEvent) => {
    e.preventDefault();
    if (password === 'doc123') {
      sessionStorage.setItem('isDoctorAuthenticated', 'true');
      setShowPasswordModal(false);
      setPassword('');
      setErrorMsg('');
      router.push('/doctor');
    } else {
      setErrorMsg('❌ Incorrect Password!');
    }
  };

  return (
    <div style={{ minHeight: '100vh', background: 'linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%)', padding: '15px 12px', fontFamily: 'system-ui, -apple-system, sans-serif' }}>
      
      {/* Responsive Inline CSS Fix */}
      <style jsx global>{`
        .nav-container {
          display: flex;
          justify-content: space-between;
          align-items: center;
          background: #ffffff;
          padding: 12px 16px;
          border-radius: 14px;
          box-shadow: 0 4px 15px rgba(0,0,0,0.04);
          margin-bottom: 20px;
        }
        .live-card {
          background: #ffffff;
          padding: 24px 16px;
          border-radius: 20px;
          box-shadow: 0 10px 25px rgba(0,0,0,0.05);
          text-align: center;
        }
        .token-box {
          background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
          border: 2px solid #93c5fd;
          padding: 24px 12px;
          border-radius: 20px;
          margin: 20px auto;
          max-width: 100%;
        }
        .token-number {
          font-size: clamp(52px, 15vw, 76px);
          font-weight: 900;
          color: #1d4ed8;
          margin: 8px 0;
          line-height: 1;
        }
        .stats-grid {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 10px;
        }
        @media (max-width: 480px) {
          .nav-title {
            font-size: 18px !important;
          }
          .nav-btn {
            padding: 6px 12px !important;
            font-size: 13px !important;
          }
        }
      `}</style>

      <div style={{ maxWidth: '650px', margin: '0 auto' }}>
        
        {/* Navigation Bar */}
        <nav className="nav-container">
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span style={{ fontSize: '20px' }}>🏥</span>
            <h2 className="nav-title" style={{ margin: 0, color: '#1e293b', fontSize: '20px', fontWeight: '800' }}>
              Medi<span style={{ color: '#2563eb' }}>Queue</span>
            </h2>
          </div>
          <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
            <Link href="/reception" className="nav-btn" style={{ padding: '8px 14px', color: '#475569', textDecoration: 'none', fontWeight: '600', fontSize: '14px', borderRadius: '8px', background: '#f1f5f9' }}>
              Reception
            </Link>
            <button 
              onClick={() => setShowPasswordModal(true)} 
              className="nav-btn"
              style={{ background: '#2563eb', color: '#ffffff', border: 'none', padding: '8px 14px', borderRadius: '8px', fontWeight: '600', fontSize: '14px', cursor: 'pointer' }}
            >
              👨‍⚕️ Doctor
            </button>
          </div>
        </nav>

        {/* Live OPD Main Board */}
        <div className="live-card">
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', background: '#dbeafe', color: '#1e40af', padding: '4px 12px', borderRadius: '20px', fontSize: '12px', fontWeight: '700' }}>
            <span style={{ width: '6px', height: '6px', background: '#2563eb', borderRadius: '50%', display: 'inline-block' }}></span>
            LIVE OPD BOARD
          </div>

          <h1 style={{ color: '#0f172a', fontSize: '24px', marginTop: '12px', marginBottom: '4px', fontWeight: '800' }}>Dr. Sharma Clinic</h1>
          <p style={{ color: '#64748b', fontSize: '13px', margin: 0 }}>General Physician | Cabin 04</p>

          {/* Token Box */}
          <div className="token-box">
            <p style={{ margin: 0, color: '#1e40af', fontSize: '12px', fontWeight: '800', letterSpacing: '1px' }}>NOW SERVING</p>
            <h2 className="token-number">
              {currentServing !== null ? `#${currentServing}` : '---'}
            </h2>
            <p style={{ margin: 0, color: '#0f172a', fontWeight: '700', fontSize: '20px' }}>
              {patientName || 'Cabin Free'}
            </p>
          </div>

          {/* Stats Bar */}
          <div className="stats-grid">
            <div style={{ background: '#f8fafc', padding: '14px', borderRadius: '12px', border: '1px solid #e2e8f0' }}>
              <p style={{ margin: 0, fontSize: '12px', color: '#64748b', fontWeight: '600' }}>Waiting</p>
              <h3 style={{ margin: '4px 0 0 0', fontSize: '20px', color: '#0f172a', fontWeight: '800' }}>{waitingCount}</h3>
            </div>
            <div style={{ background: '#f8fafc', padding: '14px', borderRadius: '12px', border: '1px solid #e2e8f0' }}>
              <p style={{ margin: 0, fontSize: '12px', color: '#64748b', fontWeight: '600' }}>Est. Wait</p>
              <h3 style={{ margin: '4px 0 0 0', fontSize: '20px', color: '#2563eb', fontWeight: '800' }}>~{waitingCount * 5}m</h3>
            </div>
          </div>
        </div>

      </div>

      {/* Doctor Password Modal Mobile Optimized */}
      {showPasswordModal && (
        <div style={{ position: 'fixed', top: 0, left: 0, width: '100%', height: '100%', background: 'rgba(15, 23, 42, 0.7)', backdropFilter: 'blur(4px)', display: 'flex', justifyContent: 'center', alignItems: 'center', zIndex: 1000, padding: '15px' }}>
          <div style={{ background: '#ffffff', padding: '24px 20px', borderRadius: '18px', width: '100%', maxWidth: '320px', textAlign: 'center', boxShadow: '0 20px 40px rgba(0,0,0,0.2)' }}>
            <h3 style={{ marginTop: 0, color: '#0f172a', fontSize: '18px', fontWeight: '700' }}>🔐 Doctor Access</h3>
            <p style={{ fontSize: '12px', color: '#64748b', marginBottom: '15px' }}>Enter passcode to access dashboard.</p>
            
            <form onSubmit={handleDoctorAccess}>
              <input 
                type="password" 
                placeholder="Passcode" 
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                style={{ width: '100%', padding: '12px', borderRadius: '8px', border: '1.5px solid #cbd5e1', marginBottom: '10px', boxSizing: 'border-box', outline: 'none', fontSize: '16px' }}
                autoFocus
              />

              {errorMsg && <p style={{ color: '#ef4444', fontSize: '12px', fontWeight: '600', margin: '0 0 10px 0' }}>{errorMsg}</p>}

              <div style={{ display: 'flex', gap: '8px' }}>
                <button 
                  type="button" 
                  onClick={() => { setShowPasswordModal(false); setErrorMsg(''); setPassword(''); }} 
                  style={{ flex: 1, padding: '10px', background: '#f1f5f9', color: '#475569', border: 'none', borderRadius: '8px', cursor: 'pointer', fontWeight: '600', fontSize: '14px' }}
                >
                  Cancel
                </button>
                <button 
                  type="submit" 
                  style={{ flex: 1, padding: '10px', background: '#2563eb', color: '#ffffff', border: 'none', borderRadius: '8px', cursor: 'pointer', fontWeight: '600', fontSize: '14px' }}
                >
                  Enter
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}