import React from 'react';
import Sidebar from './components/Sidebar';
import DashboardStats from './components/DashboardStats';

export default function App() {
  return (
    <div className="flex bg-slate-100 min-h-screen">
      <Sidebar />
      <main className="flex-1 p-8">
        <h1 className="text-2xl font-bold text-slate-800">MediVue Dashboard</h1>
        <DashboardStats />
      </main>
    </div>
  );
}