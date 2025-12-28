import React, { useState } from 'react';
import Level1 from './components/Level1';
import Level2 from './components/Level2';
import { Camera, Sparkles, Video, Lock, Zap } from 'lucide-react';

function App() {
  const [activeTab, setActiveTab] = useState('level1');
  const [level1Result, setLevel1Result] = useState(null);

  const handleLevel1Success = (resultUrl) => {
    setLevel1Result(resultUrl);
    // User must manually approve in Level 1 before switching to Level 2
  };

  return (
    <div className="min-h-screen flex flex-col font-sans selection:bg-accent-primary selection:text-white">
      {/* Decorative Background Elements */}
      <div className="fixed inset-0 pointer-events-none z-0">
        <div className="absolute top-0 left-1/4 w-96 h-96 bg-accent-primary/20 rounded-full blur-[128px] animate-float"></div>
        <div className="absolute bottom-0 right-1/4 w-96 h-96 bg-accent-secondary/20 rounded-full blur-[128px] animate-float" style={{ animationDelay: '2s' }}></div>
      </div>

      {/* Header */}
      <header className="sticky top-0 z-50 glass-panel border-b-0 border-b-brand-800/50">
        <div className="max-w-6xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 bg-gradient-to-br from-accent-primary to-accent-secondary rounded-xl flex items-center justify-center shadow-lg shadow-accent-primary/20">
              <Camera size={22} className="text-white" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-white">AI Selfie <span className="gradient-text">Studio</span></h1>
              <p className="text-[10px] text-gray-400 uppercase tracking-widest font-semibold flex items-center gap-1">
                <Zap size={10} className="text-accent-secondary" /> Powered by GenAI
              </p>
            </div>
          </div>

          <div className="hidden md:flex items-center gap-6 text-xs text-gray-400 font-medium">
            <span className="flex items-center gap-2 px-3 py-1 rounded-full bg-brand-800/50 border border-white/5"><Sparkles size={12} className="text-accent-primary" /> Stable Diffusion XL</span>
            <span className="flex items-center gap-2 px-3 py-1 rounded-full bg-brand-800/50 border border-white/5"><Video size={12} className="text-accent-secondary" /> Motion Generation</span>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-5xl mx-auto w-full px-6 py-12 relative z-10">

        {/* Tabs */}
        <div className="flex justify-center mb-12">
          <div className="glass-panel p-1.5 rounded-2xl flex shadow-2xl relative overflow-hidden">
            <button
              onClick={() => setActiveTab('level1')}
              className={`px-8 py-3 rounded-xl font-bold transition-all duration-300 flex items-center gap-2 relative z-10 ${activeTab === 'level1'
                ? 'bg-gradient-to-r from-accent-primary to-accent-glow text-white shadow-lg scale-105'
                : 'text-gray-400 hover:text-white hover:bg-white/5'
                }`}
            >
              <Sparkles size={18} />
              <span>Backdrop</span>
            </button>
            <button
              onClick={() => level1Result && setActiveTab('level2')}
              disabled={!level1Result}
              className={`px-8 py-3 rounded-xl font-bold transition-all duration-300 flex items-center gap-2 relative z-10 ${activeTab === 'level2'
                ? 'bg-gradient-to-r from-accent-secondary to-pink-600 text-white shadow-lg scale-105'
                : !level1Result
                  ? 'text-gray-700 cursor-not-allowed'
                  : 'text-gray-400 hover:text-white hover:bg-white/5'
                }`}
            >
              {level1Result ? <Video size={18} /> : <Lock size={16} />}
              <span>Motion</span>
            </button>
          </div>
        </div>

        {/* Tab Content */}
        <div className="transition-all duration-500 ease-in-out transform">
          {activeTab === 'level1' ? (
            <div className="animate-slide-up">
              <Level1 onSuccess={handleLevel1Success} />
            </div>
          ) : (
            <div className="animate-slide-up">
              <Level2 sourceImage={level1Result} />
            </div>
          )}
        </div>

      </main>

      {/* Footer */}
      <footer className="text-center text-gray-500 text-sm py-8 relative z-10 glass-panel border-t border-t-white/5 mt-auto">
        <p className="flex items-center justify-center gap-2">
          Built with <span className="text-white font-bold">React</span> & <span className="text-white font-bold">FastAPI</span>
          <span className="w-1 h-1 bg-gray-500 rounded-full"></span>
          Running Locally
        </p>
      </footer>
    </div>
  );
}

export default App;
