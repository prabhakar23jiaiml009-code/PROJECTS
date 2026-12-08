'use client';

import React, { useState, useEffect } from 'react';
import { supabase } from '../../lib/supabase';

interface TokenItem {
  id: string;
  token_number: number;
  patient_name: string;
  phone_number: string;
  doctor_name: string;
  status: string;
  created_at: string;
}

export default function ReceptionPage() {
  const [patientName, setPatientName] = useState('');
  const [phone, setPhone] = useState('');
  const [doctor, setDoctor] = useState('Dr. Sharma (General Physician)');
  const [tokens, setTokens] = useState<TokenItem[]>([]);
  const [lastTokenNum, setLastTokenNum] = useState(100);
  const [sendingWhatsappId, setSendingWhatsappId] = useState<string | null>(null);

  useEffect(() => {
    fetchTokens();

    const channel = supabase
      .channel('public:queue')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'queue' }, () => {
        fetchTokens();
      })
      .subscribe();

    return () => {
      supabase.removeChannel(channel);
    };
  }, []);

  const fetchTokens = async () => {
    const { data, error } = await supabase
      .from('queue')
      .select('*')
      .neq('status', 'completed')
      .order('token_number', { ascending: true });

    if (!error && data) {
      setTokens(data);
    }

    const { data: maxData } = await supabase
      .from('queue')
      .select('token_number')
      .order('token_number', { ascending: false })
      .limit(1);

    if (maxData && maxData.length > 0) {
      setLastTokenNum(maxData[0].token_number);
    } else {
      setLastTokenNum(100);
    }
  };

  const sendWhatsAppNotification = async (phoneNumber: string, tokenNum: number, name: string, doc: string) => {
    if (!phoneNumber || phoneNumber.length < 10) return;
    try {
      await fetch('/api/send-whatsapp', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          phone: phoneNumber,
          tokenNumber: tokenNum,
          patientName: name,
          doctorName: doc,
        }),
      });
    } catch (err) {
      console.error('Failed to send WhatsApp API call', err);
    }
  };

  const handleAddPatient = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!patientName) return;

    const nextTokenNum = lastTokenNum + 1;

    const { error } = await supabase.from('queue').insert([
      {
        token_number: nextTokenNum,
        patient_name: patientName,
        phone_number: phone || 'N/A',
        doctor_name: doctor,
        status: 'waiting',
      },
    ]);

    if (error) {
      alert('Error creating token: ' + error.message);
    } else {
      if (phone) {
        sendWhatsAppNotification(phone, nextTokenNum, patientName, doctor);
      }

      setPatientName('');
      setPhone('');
      alert(`Token Generated Successfully! Token #${nextTokenNum}`);
      fetchTokens();
    }
  };

  const handleManualWhatsApp = async (item: TokenItem) => {
    setSendingWhatsappId(item.id);
    await sendWhatsAppNotification(item.phone_number, item.token_number, item.patient_name, item.doctor_name);
    
    const text = encodeURIComponent(
      `🏥 *MediQueue OPD Ticket*\nHi ${item.patient_name},\nToken No: #${item.token_number}\nDoctor: ${item.doctor_name}\nTrack live status here: http://localhost:3000`
    );
    window.open(`https://wa.me/91${item.phone_number.replace(/\D/g, '')}?text=${text}`, '_blank');
    
    setSendingWhatsappId(null);
  };

  const handlePrintSlip = (token: TokenItem) => {
    const printWindow = window.open('', '_blank', 'width=350,height=450');
    if (printWindow) {
      printWindow.document.write(`
        <html>
          <head>
            <title>MediQueue Ticket #${token.token_number}</title>
            <style>
              body { font-family: monospace; text-align: center; padding: 20px; }
              .ticket { border: 1px dashed #000; padding: 15px; border-radius: 8px; }
              h2 { margin: 5px 0; }
              .num { font-size: 40px; font-weight: bold; margin: 10px 0; }
            </style>
          </head>
          <body>
            <div class="ticket">
              <h2>MediQueue Clinic</h2>
              <p>${token.doctor_name}</p>
              <hr/>
              <div class="num">#${token.token_number}</div>
              <p><strong>Patient:</strong> ${token.patient_name}</p>
              <p><strong>Date:</strong> ${new Date(token.created_at).toLocaleTimeString()}</p>
              <hr/>
              <p>Please wait for your token to be called.</p>
            </div>
            <script>window.print(); window.close();</script>
          </body>
        </html>
      `);
      printWindow.document.close();
    }
  };

  return (
    <div style={{ minHeight: '100vh', background: '#f8fafc', padding: '15px 12px', fontFamily: 'system-ui, -apple-system, sans-serif' }}>
      
      <div style={{ maxWidth: '950px', margin: '0 auto' }}>
        
        {/* Header */}
        <header style={{ marginBottom: '20px', background: '#ffffff', padding: '16px', borderRadius: '14px', boxShadow: '0 2px 10px rgba(0,0,0,0.03)' }}>
          <h1 style={{ color: '#2563eb', fontSize: '22px', fontWeight: 'bold', margin: 0 }}>MediQueue Desk 📋</h1>
          <p style={{ color: '#64748b', fontSize: '13px', margin: '4px 0 0 0' }}>Live Reception & Patient Registration</p>
        </header>

        {/* Responsive Grid Container */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
          
          {/* Form Section */}
          <div style={{ background: '#ffffff', padding: '20px', borderRadius: '16px', boxShadow: '0 4px 12px rgba(0,0,0,0.04)', border: '1px solid #f1f5f9' }}>
            <h2 style={{ fontSize: '16px', fontWeight: 'bold', marginBottom: '15px', color: '#0f172a' }}>➕ New Patient Entry</h2>
            <form onSubmit={handleAddPatient}>
              <div style={{ marginBottom: '12px' }}>
                <label style={{ display: 'block', fontSize: '13px', marginBottom: '5px', fontWeight: '600', color: '#475569' }}>Patient Name</label>
                <input
                  type="text"
                  placeholder="e.g. Amit Verma"
                  value={patientName}
                  onChange={(e) => setPatientName(e.target.value)}
                  style={{ width: '100%', padding: '11px', borderRadius: '8px', border: '1px solid #cbd5e1', outline: 'none', fontSize: '14px', boxSizing: 'border-box' }}
                  required
                />
              </div>
              <div style={{ marginBottom: '12px' }}>
                <label style={{ display: 'block', fontSize: '13px', marginBottom: '5px', fontWeight: '600', color: '#475569' }}>Phone Number</label>
                <input
                  type="tel"
                  placeholder="10 digit phone number"
                  value={phone}
                  onChange={(e) => setPhone(e.target.value)}
                  style={{ width: '100%', padding: '11px', borderRadius: '8px', border: '1px solid #cbd5e1', outline: 'none', fontSize: '14px', boxSizing: 'border-box' }}
                />
              </div>
              <div style={{ marginBottom: '18px' }}>
                <label style={{ display: 'block', fontSize: '13px', marginBottom: '5px', fontWeight: '600', color: '#475569' }}>Select Doctor</label>
                <select
                  value={doctor}
                  onChange={(e) => setDoctor(e.target.value)}
                  style={{ width: '100%', padding: '11px', borderRadius: '8px', border: '1px solid #cbd5e1', fontSize: '14px', boxSizing: 'border-box', background: '#ffffff' }}
                >
                  <option>Dr. Sharma (General Physician)</option>
                  <option>Dr. Verma (Cardiologist)</option>
                  <option>Dr. Patel (Pediatrics)</option>
                </select>
              </div>
              <button
                type="submit"
                style={{ width: '100%', background: '#2563eb', color: '#fff', padding: '12px', border: 'none', borderRadius: '8px', fontWeight: 'bold', fontSize: '15px', cursor: 'pointer', boxShadow: '0 4px 10px rgba(37,99,235,0.2)' }}
              >
                Issue Token Ticket (+)
              </button>
            </form>
          </div>

          {/* Queue Table Section */}
          <div style={{ background: '#ffffff', padding: '20px', borderRadius: '16px', boxShadow: '0 4px 12px rgba(0,0,0,0.04)', border: '1px solid #f1f5f9', overflow: 'hidden' }}>
            <h2 style={{ fontSize: '16px', fontWeight: 'bold', marginBottom: '15px', color: '#0f172a' }}>📋 Active Queue ({tokens.length})</h2>
            
            {/* Scrollable Container for Mobile */}
            <div style={{ overflowX: 'auto' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', minWidth: '320px' }}>
                <thead>
                  <tr style={{ borderBottom: '2px solid #f1f5f9', color: '#64748b', fontSize: '13px' }}>
                    <th style={{ padding: '8px' }}>Token</th>
                    <th style={{ padding: '8px' }}>Patient</th>
                    <th style={{ padding: '8px' }}>Status</th>
                    <th style={{ padding: '8px', textAlign: 'right' }}>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {tokens.length === 0 ? (
                    <tr>
                      <td colSpan={4} style={{ padding: '20px', textAlign: 'center', color: '#94a3b8', fontSize: '13px' }}>No active waiting patients.</td>
                    </tr>
                  ) : (
                    tokens.map((item) => (
                      <tr key={item.id} style={{ borderBottom: '1px solid #f1f5f9' }}>
                        <td style={{ padding: '10px 8px', fontWeight: 'bold', color: '#2563eb', fontSize: '14px' }}>#{item.token_number}</td>
                        <td style={{ padding: '10px 8px' }}>
                          <div style={{ fontWeight: '600', fontSize: '14px', color: '#1e293b' }}>{item.patient_name}</div>
                          <div style={{ fontSize: '11px', color: '#94a3b8' }}>{item.phone_number}</div>
                        </td>
                        <td style={{ padding: '10px 8px' }}>
                          <span style={{
                            padding: '3px 8px',
                            borderRadius: '12px',
                            fontSize: '11px',
                            fontWeight: '600',
                            textTransform: 'capitalize',
                            background: item.status === 'in_progress' ? '#dcfce7' : '#fef3c7',
                            color: item.status === 'in_progress' ? '#166534' : '#92400e',
                            whiteSpace: 'nowrap'
                          }}>
                            {item.status.replace('_', ' ')}
                          </span>
                        </td>
                        <td style={{ padding: '10px 8px', textAlign: 'right' }}>
                          <div style={{ display: 'inline-flex', gap: '4px' }}>
                            <button
                              onClick={() => handleManualWhatsApp(item)}
                              style={{ padding: '6px 8px', fontSize: '11px', background: '#25d366', color: '#fff', border: 'none', borderRadius: '6px', cursor: 'pointer', fontWeight: 'bold' }}
                            >
                              💬 WA
                            </button>
                            <button
                              onClick={() => handlePrintSlip(item)}
                              style={{ padding: '6px 8px', fontSize: '11px', background: '#f1f5f9', border: '1px solid #cbd5e1', color: '#475569', borderRadius: '6px', cursor: 'pointer' }}
                            >
                              🖨️ Print
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>

        </div>

      </div>
    </div>
  );
}