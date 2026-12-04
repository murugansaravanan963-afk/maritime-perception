// Prefilter study: what the Pi must do before sending only passing anchors to the FPGA,
// and the CPU-only pipeline that uses the same shortcut. Reuses cpu_bench.cpp's exact
// functions (its main is renamed), so arithmetic and checkpoints are identical.
//   prefilter_bench VECTOR_DIR ITERATIONS WARMUP
#define main cpu_bench_main
#include "cpu_bench.cpp"
#undef main

// Per-candidate SPI record (mode B): anchor_idx u16, cls u8, score_q u8, bbox[64].
constexpr int REC_BYTES=68, HEADER_BYTES=16, CRC_BYTES=2;

// Argmax + threshold over all anchors; candidates stay in anchor order, capped like the RTL.
void prefilter(const Params& p,const Frame& f,Work& w) {
    w.cand.clear(); w.n_pass=0;
    for(int a=0;a<p.n;++a) {
        const auto* s=f.s.data()+a*p.nc;
        int c=0,sc=s[0];
        for(int j=1;j<p.nc;++j) if(s[j]>sc) {sc=s[j]; c=j;}
        if(sc>=p.thr) {
            ++w.n_pass; w.cls[a]=c; w.sq[a]=sc;
            if(w.cand.size()<std::size_t(p.cap)) w.cand.push_back(a);
        }
    }
    w.overflow=w.n_pass>p.cap;
}
std::size_t pack(const Frame& f,const Work& w,std::vector<std::uint8_t>& buf) {
    std::size_t n=HEADER_BYTES;
    for(int a:w.cand) {
        buf[n]=std::uint8_t(a>>8); buf[n+1]=std::uint8_t(a); buf[n+2]=std::uint8_t(w.cls[a]); buf[n+3]=std::uint8_t(w.sq[a]);
        std::copy_n(f.b.data()+a*64,64,buf.data()+n+4); n+=REC_BYTES;
    }
    return n+CRC_BYTES;
}
// DFL + decode only for the candidates, then the unchanged NMS.
void candidate_pipeline(const Params& p,const std::vector<I>& lut,const std::vector<Anchor>& an,const Frame& f,Work& w) {
    prefilter(p,f,w);
    for(int a:w.cand) {
        for(int side=0;side<4;++side) {
            const auto* q=f.b.data()+a*64+side*16;
            int mx=*std::max_element(q,q+16);
            I sum=0,weighted=0;
            for(int j=0;j<16;++j) { I e=lut[std::min(mx-int(q[j]),p.depth-1)]; sum+=e; weighted+=j*e; }
            w.off[a][side]=int((weighted<<8)/sum);
        }
        const auto& g=an[a]; const auto& o=w.off[a];
        w.box[a]={std::clamp(g.cx-o[0]*g.stride/16,0,p.w*16),std::clamp(g.cy-o[1]*g.stride/16,0,p.h*16),
                  std::clamp(g.cx+o[2]*g.stride/16,0,p.w*16),std::clamp(g.cy+o[3]*g.stride/16,0,p.h*16)};
        const auto& b=w.box[a]; w.area[a]=I(b[2]-b[0])*(b[3]-b[1]);
    }
    nms(p,w);
}
void check_prefilter(const Params& p,const Frame& f,const Work& w) {
    std::vector<int> want;
    for(int a=0;a<p.n;++a) if(f.exp_dec[a*7+6]) want.push_back(a);
    if(want.size()>std::size_t(p.cap)) want.resize(p.cap);
    if(want!=w.cand) throw std::runtime_error("Prefilter candidates differ from exp_decode: "+f.name);
    for(int a:w.cand) if(w.cls[a]!=f.exp_dec[a*7+4] || w.sq[a]!=f.exp_dec[a*7+5])
        throw std::runtime_error("Prefilter class/score differ from exp_decode: "+f.name);
}
void check_nms(const Params& p,const Frame& f,const Work& w) {
    std::vector<I> nm{I(w.kept.size()),I(w.overflow)};
    for(int a:w.kept) { for(int v:w.box[a]) nm.push_back(v); nm.insert(nm.end(),{w.cls[a],w.sq[a],a}); }
    if(nm!=f.exp_nms) throw std::runtime_error("Candidate pipeline NMS differs from exp_nms: "+f.name);
}
int main(int argc,char** argv) {try {
    if(argc!=4) throw std::runtime_error("Usage: prefilter_bench VECTOR_DIR ITERATIONS WARMUP");
    int it=std::stoi(argv[2]),warm=std::stoi(argv[3]);
    if(it<1 || it>1000000 || warm<0) throw std::runtime_error("Bad iteration count");
    fs::path root=argv[1]; Params p=params(root); auto an=anchors(p); auto lut=readhex(root/"dfl_exp_lut.mem");
    std::vector<Frame> frames;
    std::vector<fs::path> dirs;
    for(const auto& e:fs::directory_iterator(root))
        if(e.is_directory() && std::regex_match(e.path().filename().string(),std::regex("frame_[0-9]+"))) dirs.push_back(e.path());
    std::sort(dirs.begin(),dirs.end());
    for(const auto& dir:dirs) {
        Frame f; f.name=dir.filename().string(); auto b=readhex(dir/"in_bbox.hex"),s=readhex(dir/"in_score.hex");
        if(b.size()!=std::size_t(p.n)*64 || s.size()!=std::size_t(p.n)*p.nc) throw std::runtime_error("Input size mismatch");
        f.b.assign(b.begin(),b.end()); f.s.assign(s.begin(),s.end());
        f.exp_off=readhex(dir/"exp_dfl.hex"); f.exp_dec=readhex(dir/"exp_decode.hex"); f.exp_nms=readhex(dir/"exp_nms.hex");
        frames.push_back(std::move(f));
    }
    if(frames.empty()) throw std::runtime_error("No frames");
    Work w(p); std::vector<std::uint8_t> buf(HEADER_BYTES+std::size_t(p.cap)*REC_BYTES+CRC_BYTES);
    std::vector<std::size_t> cands,bytes;
    for(const auto& f:frames) {
        run(p,lut,an,f,w); verify(p,f,w);
        prefilter(p,f,w); check_prefilter(p,f,w); cands.push_back(w.cand.size()); bytes.push_back(pack(f,w,buf));
        candidate_pipeline(p,lut,an,f,w); check_nms(p,f,w);
    }
    const char* names[]={"prefilter_argmax_threshold","prefilter_plus_pack_spi_buffer","cpu_candidate_pipeline","cpu_full_baseline"};
    std::uint64_t checksum=0;
    auto call=[&](int mode,const Frame& f) {
        switch(mode) {
            case 0: prefilter(p,f,w); checksum+=w.cand.size(); break;
            case 1: prefilter(p,f,w); checksum+=pack(f,w,buf)+buf[HEADER_BYTES+4]; break;
            case 2: candidate_pipeline(p,lut,an,f,w); checksum+=w.kept.size(); break;
            default: run(p,lut,an,f,w); checksum+=w.kept.size();
        }
    };
    std::cout.precision(10);
    std::cout<<"{\"engine\":\"prefilter_bench\",\"golden_checkpoints\":\"all_pass\",\"threads\":1,\"iterations_per_frame\":"<<it
      <<",\"anchors\":"<<p.n<<",\"classes\":"<<p.nc<<",\"score_q_threshold\":"<<p.thr
      <<",\"spi_record_bytes\":"<<REC_BYTES<<",\"spi_header_bytes\":"<<HEADER_BYTES+CRC_BYTES<<",\"frames\":[";
    for(std::size_t k=0;k<frames.size();++k)
        std::cout<<(k?",":"")<<"{\"name\":\""<<frames[k].name<<"\",\"candidates\":"<<cands[k]<<",\"spi_bytes\":"<<bytes[k]<<"}";
    std::cout<<"],\"modes\":{";
    for(int mode=0;mode<4;++mode) {
        for(int r=0;r<warm;++r) for(const auto& f:frames) call(mode,f);
        std::vector<double> all; all.reserve(std::size_t(it)*frames.size());
        // Round-robin over resident frames, as in cpu_bench.
        for(int r=0;r<it;++r) for(const auto& f:frames) {
            auto t0=Clock::now(); call(mode,f); auto t1=Clock::now(); all.push_back(ms(t0,t1));
        }
        std::cout<<(mode?",":"")<<"\""<<names[mode]<<"\":"; stats(all);
    }
    std::cout<<"},\"checksum\":"<<checksum<<"}\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<"ERROR: "<<e.what()<<"\n"; return 1;}}
