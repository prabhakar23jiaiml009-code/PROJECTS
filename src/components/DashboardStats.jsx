// components/DashboardStats.jsx
import React from 'react';
import { Users, CalendarCheck, Clock, TrendingUp } from 'lucide-react';

const stats = [
  { title: 'Total Patients', value: '1,248', change: '+12%', icon: Users, color: 'bg-blue-500' },
  { title: 'Appointments Today', value: '42', change: '+8%', icon: CalendarCheck, color: 'bg-emerald-500' },
  { title: 'Pending Queue', value: '11', change: '-3%', icon: Clock, color: 'bg-amber-500' },
];

export default function DashboardStats() {
  return (
    <div className="grid grid-cols-1 md:grid-cols-3 gap-6 my-6">
      {stats.map((item, index) => {
        const Icon = item.icon;
        return (
          <div key={index} className="p-6 bg-white rounded-2xl border border-slate-100 shadow-sm hover:shadow-md transition-shadow">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider">{item.title}</p>
                <h3 className="text-2xl font-bold text-slate-800 mt-2">{item.value}</h3>
              </div>
              <div className={`p-3 rounded-xl text-white ${item.color}`}>
                <Icon className="w-6 h-6" />
              </div>
            </div>
            <div className="mt-4 flex items-center gap-1 text-xs text-emerald-600 font-medium">
              <TrendingUp className="w-3.5 h-3.5" />
              <span>{item.change} vs last week</span>
            </div>
          </div>
        );
      })}
    </div>
  );
}