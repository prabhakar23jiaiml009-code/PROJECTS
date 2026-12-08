'use client';

import React, { useState, useEffect } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { supabase } from '../../lib/supabase';

interface Patient {
  id: string;
  token_number: number;
  patient_name: string;
  status: 'waiting' | 'in_progress' | 'completed' | 'cancelled';
  created_at: string;
}

export default function DoctorView() {
  const router = useRouter();
  const [isAuthenticated, setIsAuthenticated] = useState<boolean>(false);
  const [queue, setQueue] = useState<Patient[]>([]);
  const [currentServing, setCurrentServing] = useState<Patient | null>(null);
  const [searchTerm, setSearchTerm] = useState<string>('');
  const [completedCount, setCompletedCount] = useState<number>(0);

  useEffect(() => {
    const authStatus = sessionStorage.getItem('isDoctorAuthenticated');
    if (authStatus !== 'true') {
      router.push('/');
    } else {
      setIsAuthenticated(true);
    }
  }, [router]);

  const playAlertSound = () => {
    try {
      const audioCtx = new (window.AudioContext || (window as any).webkitAudioContext)();
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(587.33, audioCtx.currentTime);
      gain.gain.setValueAtTime(0.1, audioCtx.currentTime);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start();
      osc.stop(audioCtx.currentTime + 0.4);
    } catch (e) {
      console.log('Audio alert blocked');
    }
  };

  const fetchQueueData = async () => {
    const { data: active } = await supabase
      .from('queue')
      .select('*')
      .eq('status', 'in_progress')
      .order('token_number', { ascending: true })
      .limit(1);

    setCurrentServing(active && active.length > 0 ? active[0] : null);

    const { data: waitingList } = await supabase
      .from('queue')
      .select('*')
      .eq('status', 'waiting')
      .order('token_number', { ascending: true });

    setQueue(waitingList || []);

    const { count } = await supabase
      .from('queue')
      .select('*', { count: 'exact', head: true })
      .eq('status', 'completed');

    setCompletedCount(count || 0);
  };

  useEffect(() => {
    if (!isAuthenticated) return;
    fetchQueueData();

    const channel = supabase
      .channel('public:doctor_dashboard')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'queue' }, () => {
        fetchQueueData();
      })
      .subscribe();

    return () => {
      supabase.removeChannel(channel);
    };
  }, [isAuthenticated]);

  const callNextPatient = async () => {
    playAlertSound();
    if (currentServing) {
      await supabase.from('queue').update({ status: 'completed' }).eq('id', currentServing.id);
    }

    if (queue.length > 0) {
      await supabase.from('queue').update({ status: 'in_progress' }).eq('id', queue[0].id);
    }
  };

  const callPriorityPatient = async (patientId: string) => {
    playAlertSound();
    if (currentServing) {
      await supabase.from('queue').update({ status: 'completed' }).eq('id', currentServing.id);
    }
    await supabase.from('queue').update({ status: 'in_progress' }).eq('id', patientId);
  };

  const cancelPatient = async (patientId: string) => {
    await supabase.from('queue').update({ status: 'cancelled' }).eq('id', patientId);
  };

  const handleLogout = () => {
    sessionStorage.removeItem('isDoctorAuthenticated');
    router.push('/');
  };

  const filteredQueue = queue.filter(p => 
    p.patient_name.toLowerCase().includes(searchTerm.toLowerCase()) || 
    p.token_number.toString().includes(searchTerm)
  );

  if (!isAuthenticated) return null;

  return (
    <div style={{ minHeight: '100vh', background: '#f8fafc', padding: '15px 12px', fontFamily: 'system-ui, -apple-system, sans-serif' }}>
      <div style={{ maxWidth: '800px', margin: '0 auto' }}>
        
        {/* Mobile Header */}
        <nav style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', background: '#ffffff', padding: '12px 16px', borderRadius: '14px', boxShadow: '0 2px 10px rgba(0,0,0,0.03)', marginBottom: '15px' }}>
          <div>
            <h2 style={{ margin: 0, color: '#0f172a', fontSize: '17px', fontWeight: '800' }}>👨‍⚕️ Doctor Desk</h2>
          </div>
          <div style={{ display: 'flex', gap: '6px' }}>
            <Link href="/" style={{ padding: '6px 12px', background: '#f1f5f9', color: '#475569', textDecoration: 'none', borderRadius: '6px', fontWeight: '600', fontSize: '12px' }}>
              Board
            </Link>
            <button 
              onClick={handleLogout} 
              style={{ background: '#fee2e2', color: '#dc2626', border: 'none', padding: '6px 12px', borderRadius: '6px', cursor: 'pointer', fontWeight: '700', fontSize: '12px' }}
            >
              Exit
            </button>
          </div>
        </nav>

        {/* Stats Grid */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '8px', marginBottom: '15px' }}>
          <div style={{ background: '#ffffff', padding: '12px', borderRadius: '12px', border: '1px solid #e2e8f0', textAlign: 'center' }}>
            <p style={{ margin: 0, fontSize: '11px', color: '#64748b', fontWeight: '600' }}>Waiting</p>
            <h3 style={{ margin: '2px 0 0 0', fontSize: '20px', color: '#2563eb', fontWeight: '800' }}>{queue.length}</h3>
          </div>
          <div style={{ background: '#ffffff', padding: '12px', borderRadius: '12px', border: '1px solid #e2e8f0', textAlign: 'center' }}>
            <p style={{ margin: 0, fontSize: '11px', color: '#64748b', fontWeight: '600' }}>Done</p>
            <h3 style={{ margin: '2px 0 0 0', fontSize: '20px', color: '#16a34a', fontWeight: '800' }}>{completedCount}</h3>
          </div>
          <div style={{ background: '#ffffff', padding: '12px', borderRadius: '12px', border: '1px solid #e2e8f0', textAlign: 'center' }}>
            <p style={{ margin: 0, fontSize: '11px', color: '#64748b', fontWeight: '600' }}>Time</p>
            <h3 style={{ margin: '2px 0 0 0', fontSize: '20px', color: '#d97706', fontWeight: '800' }}>~{queue.length * 5}m</h3>
          </div>
        </div>

        {/* Current Consultation */}
        <div style={{ background: '#ffffff', padding: '16px', borderRadius: '16px', boxShadow: '0 2px 10px rgba(0,0,0,0.03)', marginBottom: '15px' }}>
          <h3 style={{ margin: '0 0 10px 0', color: '#0f172a', fontSize: '14px', fontWeight: '700' }}>🟢 NOW SERVING</h3>
          {currentServing ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '15px', background: 'linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%)', border: '2px solid #86efac', padding: '16px', borderRadius: '14px' }}>
              <div>
                <span style={{ fontSize: '11px', background: '#16a34a', color: '#ffffff', padding: '3px 8px', borderRadius: '12px', fontWeight: '700' }}>#{currentServing.token_number}</span>
                <h2 style={{ margin: '6px 0 0 0', color: '#14532d', fontSize: '22px', fontWeight: '800' }}>{currentServing.patient_name}</h2>
              </div>
              <button 
                onClick={callNextPatient} 
                style={{ width: '100%', background: '#16a34a', color: '#ffffff', border: 'none', padding: '12px', borderRadius: '10px', fontSize: '15px', fontWeight: '800', cursor: 'pointer' }}
              >
                Complete & Call Next ➔
              </button>
            </div>
          ) : (
            <div style={{ background: '#f8fafc', padding: '20px 10px', borderRadius: '12px', textAlign: 'center', border: '1px dashed #cbd5e1' }}>
              <p style={{ margin: 0, color: '#64748b', fontSize: '13px' }}>No patient currently in cabin.</p>
              {queue.length > 0 && (
                <button 
                  onClick={callNextPatient} 
                  style={{ marginTop: '10px', background: '#2563eb', color: '#ffffff', border: 'none', padding: '10px 18px', borderRadius: '8px', fontWeight: '700', cursor: 'pointer', fontSize: '14px' }}
                >
                  Call Next (# {queue[0].token_number})
                </button>
              )}
            </div>
          )}
        </div>

        {/* Queue List */}
        <div style={{ background: '#ffffff', padding: '16px', borderRadius: '16px', boxShadow: '0 2px 10px rgba(0,0,0,0.03)' }}>
          <div style={{ marginBottom: '12px' }}>
            <input 
              type="text" 
              placeholder="🔍 Search name or token..." 
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              style={{ width: '100%', padding: '10px', borderRadius: '8px', border: '1px solid #cbd5e1', outline: 'none', fontSize: '14px', boxSizing: 'border-box' }}
            />
          </div>

          {filteredQueue.length === 0 ? (
            <p style={{ color: '#94a3b8', margin: '15px 0', textAlign: 'center', fontSize: '13px' }}>No waiting patients.</p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {filteredQueue.map((patient) => (
                <div key={patient.id} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '12px 14px', background: '#f8fafc', borderRadius: '10px', border: '1px solid #e2e8f0', gap: '8px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px', overflow: 'hidden' }}>
                    <span style={{ fontWeight: '800', color: '#2563eb', fontSize: '15px', background: '#eff6ff', padding: '4px 8px', borderRadius: '6px' }}>
                      #{patient.token_number}
                    </span>
                    <span style={{ fontWeight: '700', color: '#1e293b', fontSize: '14px', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>{patient.patient_name}</span>
                  </div>
                  
                  <div style={{ display: 'flex', gap: '5px', flexShrink: 0 }}>
                    <button 
                      onClick={() => callPriorityPatient(patient.id)}
                      style={{ background: '#dbeafe', color: '#1e40af', border: 'none', padding: '6px 8px', borderRadius: '6px', cursor: 'pointer', fontWeight: '700', fontSize: '11px' }}
                    >
                      Call
                    </button>
                    <button 
                      onClick={() => cancelPatient(patient.id)}
                      style={{ background: '#fee2e2', color: '#dc2626', border: 'none', padding: '6px 8px', borderRadius: '6px', cursor: 'pointer', fontWeight: '700', fontSize: '11px' }}
                    >
                      Remove
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

      </div>
    </div>
  );
}