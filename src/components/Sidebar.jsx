// components/Sidebar.jsx
import React, { useState } from 'react';
import { 
  LayoutDashboard, 
  UserCheck, 
  Calendar, 
  FileText, 
  Settings, 
  Sun, 
  Moon, 
  Activity 
} from 'lucide-react';

export default function Sidebar() {
  const [darkMode, setDarkMode] = useState(false);
  const [activeTab, setActiveTab] = useState('Dashboard');

  const menuItems = [
    { name: 'Dashboard', icon: LayoutDashboard },
    { name: 'Appointments', icon: Calendar },
    { name: 'Patients', icon: UserCheck },
    { name: 'Reports', icon: FileText },
    { name: 'Settings', icon: Settings },
  ];

  return (
    <aside className={`w-64 h-screen p-5 flex flex-col justify-between border-r ${darkMode ? 'bg-slate-900 text-white border-slate-800' : 'bg-white text-slate-800 border-slate-200'}`}>
      <div>
        {/* Logo Header */}
        <div className="flex items-center gap-3 mb-8 px-2">
          <div className="p-2 bg-blue-600 rounded-xl text-white">
            <Activity className="w-6 h-6" />
          </div>
          <h1 className="text-xl font-bold tracking-wide">MediVue<span className="text-blue-600">.</span></h1>
        </div>

        {/* Navigation Links */}
        <nav className="space-y-2">
          {menuItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.name;
            return (
              <button
                key={item.name}
                onClick={() => setActiveTab(item.name)}
                className={`w-full flex items-center gap-3 px-4 py-3 rounded-xl transition-all font-medium text-sm ${
                  isActive 
                    ? 'bg-blue-600 text-white shadow-lg shadow-blue-500/30' 
                    : `${darkMode ? 'hover:bg-slate-800 text-slate-400 hover:text-white' : 'hover:bg-slate-100 text-slate-600 hover:text-slate-900'}`
                }`}
              >
                <Icon className="w-5 h-5" />
                {item.name}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Dark / Light Toggle */}
      <div className="pt-4 border-t border-slate-200 dark:border-slate-800">
        <button
          onClick={() => setDarkMode(!darkMode)}
          className={`w-full flex items-center justify-between px-4 py-3 rounded-xl border ${
            darkMode 
              ? 'border-slate-800 bg-slate-800/50 text-slate-300' 
              : 'border-slate-200 bg-slate-50 text-slate-600'
          }`}
        >
          <span className="text-xs font-semibold">Mode</span>
          {darkMode ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-slate-700" />}
        </button>
      </div>
    </aside>
  );
}