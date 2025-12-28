import React, { useState } from 'react';
import axios from 'axios';
import { Upload, Image as ImageIcon, Sparkles, X, CheckCircle2, ThumbsUp, RefreshCw } from 'lucide-react';

const Level1 = ({ onSuccess }) => {
    const [selectedFiles, setSelectedFiles] = useState([]);
    const [prompt, setPrompt] = useState('');
    const [loading, setLoading] = useState(false);
    const [result, setResult] = useState(null);
    const [error, setError] = useState('');
    const [approved, setApproved] = useState(false);

    const handleFileChange = (e) => {
        if (e.target.files) {
            const files = Array.from(e.target.files).slice(0, 5);
            setSelectedFiles(files);
            setResult(null); // Reset result when new files selected
            setApproved(false);
        }
    };

    const removeFile = (index) => {
        setSelectedFiles(prev => prev.filter((_, i) => i !== index));
    };

    const handleSubmit = async (e) => {
        e.preventDefault();
        if (selectedFiles.length === 0) {
            setError("Please upload at least one selfie.");
            return;
        }
        if (!prompt) {
            setError("Please describe the background transformation.");
            return;
        }

        setLoading(true);
        setError('');
        setApproved(false);

        try {
            // 1. Upload Images
            const formData = new FormData();
            selectedFiles.forEach((file) => {
                formData.append('files', file);
            });

            const uploadRes = await axios.post('http://localhost:8000/upload', formData, {
                headers: { 'Content-Type': 'multipart/form-data' },
            });

            const uploadedInfo = uploadRes.data.uploaded_files;
            if (!uploadedInfo || uploadedInfo.length === 0) throw new Error("Upload failed");

            // 2. Generate Group Selfie
            const generateFormData = new FormData();
            generateFormData.append('prompt', prompt);

            // Collect all filenames
            const fileNames = uploadedInfo.map(f => f.filename);
            generateFormData.append('image_filenames', JSON.stringify(fileNames));

            const genRes = await axios.post('http://localhost:8000/level1/generate', generateFormData, {
                headers: { 'Content-Type': 'multipart/form-data' },
            });

            setResult(genRes.data.result_url);

        } catch (err) {
            console.error(err);
            setError("Failed to connect to AI server. Ensure backend is running.");
        } finally {
            setLoading(false);
        }
    };

    const handleApprove = () => {
        setApproved(true);
        onSuccess(result); // Unlock Level 2
    };

    const handleRegenerate = () => {
        setResult(null);
        setApproved(false);
    };

    return (
        <div className="glass-panel rounded-3xl p-8 shadow-2xl relative overflow-hidden">
            {/* Glow Effect */}
            <div className="absolute top-0 right-0 w-64 h-64 bg-accent-primary/10 blur-[80px] rounded-full pointer-events-none"></div>

            <div className="flex items-center gap-3 mb-8 relative z-10">
                <div className="w-12 h-12 bg-brand-800 rounded-2xl flex items-center justify-center border border-white/10 shadow-inner">
                    <ImageIcon size={24} className="text-accent-primary" />
                </div>
                <div>
                    <h2 className="text-2xl font-bold text-white">Transform Backdrop</h2>
                    <p className="text-gray-400 text-sm">Upload selfies & create a unified group photo</p>
                </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 relative z-10">

                {/* Input Section */}
                <div className="space-y-6">

                    {/* Drop Zone */}
                    <div className="relative group">
                        <div className={`border-2 border-dashed rounded-2xl p-8 text-center transition-all duration-300 ${selectedFiles.length > 0 ? 'border-accent-primary/50 bg-accent-primary/5' : 'border-white/10 hover:border-accent-primary/50 hover:bg-white/5'
                            }`}>
                            <input
                                type="file"
                                multiple
                                accept="image/*"
                                onChange={handleFileChange}
                                className="absolute inset-0 w-full h-full opacity-0 cursor-pointer z-20"
                                disabled={loading}
                            />
                            <div className="flex flex-col items-center gap-4 text-gray-400 group-hover:text-white transition-colors">
                                <div className="w-16 h-16 rounded-full bg-brand-900 flex items-center justify-center shadow-lg group-hover:scale-110 transition-transform duration-300">
                                    <Upload size={28} className="text-accent-primary" />
                                </div>
                                <div>
                                    <p className="font-semibold text-lg">Drop your selfies here</p>
                                    <p className="text-xs opacity-60 mt-1">Supports JPG, PNG (Max 5 people)</p>
                                </div>
                            </div>
                        </div>
                    </div>

                    {/* Thumbnails */}
                    {selectedFiles.length > 0 && (
                        <div className="space-y-2">
                            <p className="text-xs text-gray-400 ml-1">{selectedFiles.length} image{selectedFiles.length > 1 ? 's' : ''} selected</p>
                            <div className="flex gap-3 overflow-x-auto pb-2 scrollbar-hide">
                                {selectedFiles.map((file, i) => (
                                    <div key={i} className="min-w-[80px] h-[80px] rounded-xl overflow-hidden border border-white/20 relative group">
                                        <img src={URL.createObjectURL(file)} alt="preview" className="w-full h-full object-cover" />
                                        <button
                                            onClick={() => removeFile(i)}
                                            className="absolute top-1 right-1 bg-red-500/80 p-1 rounded-full opacity-0 group-hover:opacity-100 transition-opacity backdrop-blur-sm"
                                        >
                                            <X size={12} className="text-white" />
                                        </button>
                                    </div>
                                ))}
                            </div>
                        </div>
                    )}

                    {/* Prompt */}
                    <div className="space-y-2">
                        <label className="text-sm font-semibold text-gray-300 ml-1">Background Scene</label>
                        <div className="relative">
                            <textarea
                                className="w-full bg-brand-900/50 border border-white/10 rounded-xl p-4 text-white focus:ring-2 focus:ring-accent-primary/50 focus:border-accent-primary/50 focus:outline-none transition-all placeholder-gray-600 resize-none backdrop-blur-sm"
                                rows={3}
                                placeholder="Describe the background (e.g., 'Sunset beach with palm trees and golden hour lighting')"
                                value={prompt}
                                onChange={(e) => setPrompt(e.target.value)}
                                disabled={loading}
                            />
                            <Sparkles className="absolute bottom-4 right-4 text-gray-600 pointer-events-none" size={18} />
                        </div>
                    </div>

                    <button
                        onClick={handleSubmit}
                        disabled={loading || selectedFiles.length === 0}
                        className={`w-full py-4 rounded-xl font-bold flex items-center justify-center gap-3 transition-all transform duration-200 ${loading || selectedFiles.length === 0
                                ? 'bg-brand-700/50 cursor-not-allowed'
                                : 'bg-gradient-to-r from-accent-primary to-accent-secondary hover:shadow-lg hover:shadow-accent-primary/25 hover:-translate-y-1 active:scale-95'
                            }`}
                    >
                        {loading ? (
                            <>
                                <div className="w-5 h-5 border-2 border-white/30 border-t-white rounded-full animate-spin"></div>
                                <span className="animate-pulse">Creating Group Selfie...</span>
                            </>
                        ) : (
                            <>Generate Unified Selfie <Sparkles size={20} fill="currentColor" /></>
                        )}
                    </button>

                    {error && (
                        <div className="p-3 bg-red-500/10 border border-red-500/20 rounded-lg text-red-200 text-sm flex items-center gap-2">
                            <span className="w-1.5 h-1.5 bg-red-500 rounded-full"></span> {error}
                        </div>
                    )}
                </div>

                {/* Output Section */}
                <div className="bg-brand-900/50 rounded-2xl min-h-[500px] flex flex-col items-center justify-center border border-white/5 relative overflow-hidden">

                    {/* Grid Pattern */}
                    <div className="absolute inset-0 opacity-20"
                        style={{ backgroundImage: 'radial-gradient(#ffffff 1px, transparent 1px)', backgroundSize: '24px 24px' }}>
                    </div>

                    {loading ? (
                        <div className="text-center space-y-6 z-10 p-6">
                            <div className="relative mx-auto w-24 h-24">
                                <div className="absolute inset-0 border-t-4 border-accent-primary rounded-full animate-spin"></div>
                                <div className="absolute inset-2 border-r-4 border-accent-secondary rounded-full animate-spin" style={{ animationDirection: 'reverse', animationDuration: '1.5s' }}></div>
                                <div className="absolute inset-0 flex items-center justify-center">
                                    <Sparkles className="text-white animate-pulse" size={32} />
                                </div>
                            </div>
                            <div className="space-y-1">
                                <p className="text-white text-lg font-medium">AI Composing Group Selfie</p>
                                <p className="text-gray-500 text-sm">Merging {selectedFiles.length} people into one scene...</p>
                            </div>
                        </div>
                    ) : result ? (
                        <div className="relative w-full h-full p-4 z-10 flex flex-col gap-4">
                            <div className="flex-1 relative group rounded-xl overflow-hidden">
                                <img src={result} alt="Result" className="w-full h-full object-contain rounded-xl shadow-2xl" />
                            </div>

                            {/* Approval Actions */}
                            {!approved ? (
                                <div className="flex gap-3">
                                    <button
                                        onClick={handleRegenerate}
                                        className="flex-1 py-3 rounded-xl font-semibold flex items-center justify-center gap-2 bg-white/5 hover:bg-white/10 border border-white/10 transition-all"
                                    >
                                        <RefreshCw size={18} /> Regenerate
                                    </button>
                                    <button
                                        onClick={handleApprove}
                                        className="flex-1 py-3 rounded-xl font-bold flex items-center justify-center gap-2 bg-gradient-to-r from-green-500 to-emerald-600 hover:shadow-lg hover:shadow-green-500/25 transition-all"
                                    >
                                        <ThumbsUp size={18} /> Approve & Continue
                                    </button>
                                </div>
                            ) : (
                                <div className="p-4 bg-green-500/10 border border-green-500/20 rounded-xl text-green-200 text-center">
                                    <CheckCircle2 className="inline mr-2" size={20} />
                                    <span className="font-semibold">Approved! Level 2 Unlocked</span>
                                </div>
                            )}
                        </div>
                    ) : (
                        <div className="text-center space-y-3 z-10 opacity-40">
                            <ImageIcon size={48} className="mx-auto" />
                            <p className="text-gray-500">Your unified group selfie will appear here</p>
                        </div>
                    )}
                </div>
            </div>
        </div>
    );
};

export default Level1;
