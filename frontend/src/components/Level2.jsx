import React, { useState } from 'react';
import axios from 'axios';
import { Video, Play, Download, Loader, Film, ArrowRight, Image, Grid, Layers } from 'lucide-react';

const Level2 = ({ sourceImage }) => {
    const [loading, setLoading] = useState(false);
    const [frameUrls, setFrameUrls] = useState([]);
    const [motionId, setMotionId] = useState(null);
    const [videoUrl, setVideoUrl] = useState(null);
    const [convertingVideo, setConvertingVideo] = useState(false);
    const [numFrames, setNumFrames] = useState(20);
    const [selectedFrame, setSelectedFrame] = useState(0);

    const handleGenerateMotion = async () => {
        setLoading(true);
        setFrameUrls([]);
        setVideoUrl(null);
        
        try {
            const formData = new FormData();
            formData.append('image_url', sourceImage);
            formData.append('num_frames', numFrames);

            const res = await axios.post('http://localhost:8000/level2/motion', formData, {
                headers: { 'Content-Type': 'multipart/form-data' },
            });

            setFrameUrls(res.data.frame_urls);
            setMotionId(res.data.motion_id);

        } catch (err) {
            console.error("Motion generation failed", err);
        } finally {
            setLoading(false);
        }
    };

    const handleConvertToVideo = async () => {
        if (!motionId) return;
        
        setConvertingVideo(true);
        try {
            const formData = new FormData();
            formData.append('motion_id', motionId);
            formData.append('fps', 10);

            const res = await axios.post('http://localhost:8000/level2/convert-to-video', formData, {
                headers: { 'Content-Type': 'multipart/form-data' },
            });

            setVideoUrl(res.data.video_url);
        } catch (err) {
            console.error("Video conversion failed", err);
        } finally {
            setConvertingVideo(false);
        }
    };

    if (!sourceImage) {
        return (
            <div className="glass-panel text-center p-16 rounded-3xl border border-white/5 flex flex-col items-center justify-center gap-4">
                <div className="w-16 h-16 bg-white/5 rounded-full flex items-center justify-center mb-2">
                    <Video size={32} className="text-gray-600" />
                </div>
                <h3 className="text-xl font-bold text-gray-300">Level Locked</h3>
                <p className="text-gray-500 max-w-sm">Complete Level 1 transformation first to unlock the AI Motion Studio.</p>
            </div>
        )
    }

    return (
        <div className="glass-panel rounded-3xl p-8 shadow-2xl relative overflow-hidden">
            {/* Background Decor */}
            <div className="absolute -bottom-20 -left-20 w-80 h-80 bg-accent-secondary/10 blur-[100px] rounded-full pointer-events-none"></div>

            <div className="flex items-center gap-3 mb-8 relative z-10">
                <div className="w-12 h-12 bg-gradient-to-br from-purple-900 to-brand-900 rounded-2xl flex items-center justify-center border border-white/10 shadow-inner">
                    <Layers size={24} className="text-accent-secondary" />
                </div>
                <div>
                    <h2 className="text-2xl font-bold text-white">Motion Frame Stack</h2>
                    <p className="text-gray-400 text-sm">Generate 15-20 motion frames for video conversion</p>
                </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start relative z-10">

                {/* Source Column */}
                <div className="flex flex-col gap-6">
                    <div className="relative rounded-2xl overflow-hidden shadow-2xl border border-white/10 aspect-[3/4] group">
                        <img src={sourceImage} alt="Source" className="w-full h-full object-cover transition-transform duration-700 group-hover:scale-105" />
                        <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/80 via-black/40 to-transparent p-6 pt-12">
                            <p className="font-bold text-white flex items-center gap-2">
                                <span className="w-2 h-2 rounded-full bg-green-500 animate-pulse"></span>
                                Source Ready
                            </p>
                        </div>
                    </div>

                    {/* Frame Count Slider */}
                    <div className="bg-white/5 rounded-xl p-4 border border-white/10">
                        <label className="text-sm text-gray-400 mb-2 block">Motion Frames: {numFrames}</label>
                        <input 
                            type="range" 
                            min="15" 
                            max="20" 
                            value={numFrames}
                            onChange={(e) => setNumFrames(parseInt(e.target.value))}
                            className="w-full h-2 bg-white/10 rounded-lg appearance-none cursor-pointer accent-accent-primary"
                        />
                        <div className="flex justify-between text-xs text-gray-500 mt-1">
                            <span>15 frames</span>
                            <span>20 frames</span>
                        </div>
                    </div>

                    <button
                        onClick={handleGenerateMotion}
                        disabled={loading}
                        className={`w-full py-5 rounded-2xl font-bold text-lg flex items-center justify-center gap-3 transition-all relative overflow-hidden group ${loading
                                ? 'bg-brand-800 cursor-not-allowed opacity-80'
                                : 'bg-white text-brand-900 hover:scale-[1.02] shadow-xl hover:shadow-white/10'
                            }`}
                    >
                        <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/40 to-transparent -translate-x-full group-hover:animate-[shimmer_1.5s_infinite]"></div>

                        {loading ? (
                            <>Generating Frames <Loader size={20} className="animate-spin" /></>
                        ) : (
                            <>Generate {numFrames} Frames <Layers size={20} className="group-hover:translate-x-1 transition-transform" /></>
                        )}
                    </button>
                </div>

                {/* Output Frames Column */}
                <div className="flex flex-col gap-6">
                    {frameUrls.length > 0 ? (
                        <>
                            {/* Main Preview */}
                            <div className="rounded-2xl overflow-hidden border border-white/10 bg-black aspect-[3/4] relative">
                                <img 
                                    src={frameUrls[selectedFrame]} 
                                    alt={`Frame ${selectedFrame + 1}`}
                                    className="w-full h-full object-contain"
                                />
                                <div className="absolute bottom-4 left-4 bg-black/70 backdrop-blur px-3 py-1 rounded-full text-sm text-white">
                                    Frame {selectedFrame + 1} / {frameUrls.length}
                                </div>
                            </div>

                            {/* Frame Thumbnails Grid */}
                            <div className="bg-white/5 rounded-xl p-4 border border-white/10">
                                <div className="flex items-center justify-between mb-3">
                                    <p className="text-sm text-gray-400 flex items-center gap-2">
                                        <Grid size={14} />
                                        Motion Frame Stack
                                    </p>
                                    <span className="text-xs text-accent-primary font-mono">{frameUrls.length} FRAMES</span>
                                </div>
                                <div className="grid grid-cols-5 gap-2 max-h-40 overflow-y-auto">
                                    {frameUrls.map((url, idx) => (
                                        <div
                                            key={idx}
                                            onClick={() => setSelectedFrame(idx)}
                                            className={`cursor-pointer rounded-lg overflow-hidden border-2 transition-all ${
                                                selectedFrame === idx 
                                                    ? 'border-accent-primary scale-105' 
                                                    : 'border-transparent opacity-70 hover:opacity-100'
                                            }`}
                                        >
                                            <img src={url} alt={`Frame ${idx + 1}`} className="w-full aspect-square object-cover" />
                                        </div>
                                    ))}
                                </div>
                            </div>

                            {/* Convert to Video Button */}
                            <button
                                onClick={handleConvertToVideo}
                                disabled={convertingVideo}
                                className={`w-full py-4 rounded-xl font-bold flex items-center justify-center gap-3 transition-all ${
                                    convertingVideo
                                        ? 'bg-purple-900/50 cursor-not-allowed'
                                        : 'bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-500 hover:to-pink-500'
                                }`}
                            >
                                {convertingVideo ? (
                                    <>Converting <Loader size={18} className="animate-spin" /></>
                                ) : (
                                    <>Convert to Video <Video size={18} /></>
                                )}
                            </button>

                            {/* Video Player */}
                            {videoUrl && (
                                <div className="rounded-2xl overflow-hidden border border-green-500/30 bg-black">
                                    <video
                                        src={videoUrl}
                                        controls
                                        autoPlay
                                        loop
                                        className="w-full aspect-video object-contain"
                                    />
                                    <div className="p-4 bg-green-900/20 flex items-center justify-between">
                                        <span className="text-green-400 text-sm flex items-center gap-2">
                                            <span className="w-2 h-2 bg-green-500 rounded-full animate-pulse"></span>
                                            Video Ready
                                        </span>
                                        <a
                                            href={videoUrl}
                                            download
                                            className="text-xs font-bold bg-white/10 px-4 py-2 rounded-full hover:bg-white/20 transition text-white flex items-center gap-2"
                                        >
                                            <Download size={14} /> Download
                                        </a>
                                    </div>
                                </div>
                            )}
                        </>
                    ) : loading ? (
                        <div className="rounded-2xl p-16 bg-white/5 border border-white/5 flex flex-col items-center justify-center gap-6">
                            <div className="flex gap-2 justify-center">
                                <div className="w-3 h-12 bg-accent-primary rounded-full animate-[music-bar_1s_ease-in-out_infinite]"></div>
                                <div className="w-3 h-12 bg-accent-primary rounded-full animate-[music-bar_1s_ease-in-out_0.2s_infinite]"></div>
                                <div className="w-3 h-12 bg-accent-primary rounded-full animate-[music-bar_1s_ease-in-out_0.4s_infinite]"></div>
                            </div>
                            <p className="text-gray-400 font-mono text-sm tracking-wider">GENERATING {numFrames} MOTION FRAMES...</p>
                        </div>
                    ) : (
                        <div className="rounded-2xl p-16 bg-white/5 border border-dashed border-white/10 flex flex-col items-center justify-center gap-4">
                            <div className="w-20 h-20 rounded-full border-2 border-dashed border-white/30 flex items-center justify-center">
                                <Layers size={32} className="text-white/30" />
                            </div>
                            <p className="text-gray-500 text-center">
                                Generate motion frames to create<br/>a smooth animation stack
                            </p>
                        </div>
                    )}
                </div>
            </div>
        </div>
    );
};

export default Level2;
