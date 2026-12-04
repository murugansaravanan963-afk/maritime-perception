// Single-threaded bit-exact CPU baseline for the supplied unsigned 8-bit handoff.
// Inputs, LUT and golden checkpoints are parsed before any timed calls.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using I=std::int64_t;
struct Params { int w,h,nc,n,thr,cap,det,num,den,depth; };
struct Anchor { int cx,cy,stride; };
struct Frame {
    std::string name;
    std::vector<std::uint8_t> b,s;
    std::vector<I> exp_off,exp_dec,exp_nms;
};
struct Work {
    std::vector<std::array<int,4>> off,box;
    std::vector<int> cls,sq,cand,idx,kept;
    std::vector<I> area;
    std::vector<std::uint8_t> alive;
    int n_pass=0; bool overflow=false;
    explicit Work(const Params& p):off(p.n),box(p.n),cls(p.n),sq(p.n),area(p.n),alive(p.cap) {
        cand.reserve(p.cap); idx.reserve(p.cap); kept.reserve(p.cap);
    }
};
struct Profile { double dfl=0,decode_score_collect=0,nms=0; };
std::vector<I> readhex(const fs::path& p) {
    std::ifstream f(p); if(!f) throw std::runtime_error("Cannot open "+p.string());
    std::vector<I> v; std::string token;
    while(f>>token) { std::size_t used=0; auto x=std::stoll(token,&used,16);
        if(used!=token.size() || x<0) throw std::runtime_error("Bad hex token");
        v.push_back(x); }
    if(!f.eof()) throw std::runtime_error("Read failure");
    return v;
}
Params params(const fs::path& root) {
    std::ifstream f(root/"rtl_params.vh"); if(!f) throw std::runtime_error("Missing rtl_params.vh");
    std::string text((std::istreambuf_iterator<char>(f)),{});
    auto get=[&](std::string k){std::smatch m;
        if(!std::regex_search(text,m,std::regex("\\b"+k+"\\s*=\\s*([0-9]+)")))
            throw std::runtime_error("Missing parameter "+k);
        return std::stoi(m[1]);};
    if(get("Q_BITS")!=8 || get("SCORE_Q_BITS")!=8 || get("DFL_BINS")!=16 ||
       get("OFF_FRAC")!=8 || get("COORD_FRAC")!=4 || get("LUT_FRAC")!=15)
        throw std::runtime_error("Unsupported input/fixed-point format; adapt benchmark explicitly");
    Params p{get("IMG_W"),get("IMG_H"),get("NUM_CLASSES"),get("N_ANCHORS"),
             get("SCORE_Q_THR"),get("MAX_CAND"),get("MAX_DET"),get("IOU_NUM"),
             get("IOU_DEN"),get("LUT_DEPTH")};
    if(p.w<=0 || p.h<=0 || p.w>4096 || p.h>4096 || p.w%32 || p.h%32 ||
       p.nc<=0 || p.nc>1000 || p.cap<=0 || p.det<=0 ||
       p.n<=0 || p.depth<=0 || p.depth>256 || p.num<=0 || p.den<=0 ||
       p.num>p.den || p.den>256 || p.thr<0 || p.thr>256)
        throw std::runtime_error("Invalid/unsupported parameters");
    return p;
}
std::vector<Anchor> anchors(const Params& p) {
    std::vector<Anchor> out;
    for(int s:{8,16,32}) for(int y=0;y<p.h/s;++y) for(int x=0;x<p.w/s;++x)
        out.push_back({(2*x+1)*s*8,(2*y+1)*s*8,s});
    if(out.size()!=std::size_t(p.n)) throw std::runtime_error("Anchor geometry mismatch");
    return out;
}
void dfl(const Params& p,const std::vector<I>& lut,const Frame& f,Work& w) {
    for(int a=0;a<p.n;++a) for(int side=0;side<4;++side) {
        const auto* q=f.b.data()+a*64+side*16;
        int mx=*std::max_element(q,q+16);
        I sum=0,weighted=0;
        for(int j=0;j<16;++j) { I e=lut[std::min(mx-int(q[j]),p.depth-1)];
            sum+=e; weighted+=j*e; }
        w.off[a][side]=int((weighted<<8)/sum);
    }
}
void decode_score(const Params& p,const std::vector<Anchor>& an,const Frame& f,Work& w) {
    w.cand.clear(); w.n_pass=0;
    for(int a=0;a<p.n;++a) {
        const auto& g=an[a]; const auto& o=w.off[a];
        w.box[a]={std::clamp(g.cx-o[0]*g.stride/16,0,p.w*16),
                  std::clamp(g.cy-o[1]*g.stride/16,0,p.h*16),
                  std::clamp(g.cx+o[2]*g.stride/16,0,p.w*16),
                  std::clamp(g.cy+o[3]*g.stride/16,0,p.h*16)};
        int c=0,sc=f.s[a*p.nc];
        for(int j=1;j<p.nc;++j) if(f.s[a*p.nc+j]>sc) {sc=f.s[a*p.nc+j]; c=j;}
        w.cls[a]=c; w.sq[a]=sc;
        if(sc>=p.thr) {++w.n_pass; if(w.cand.size()<std::size_t(p.cap)) w.cand.push_back(a);}
        const auto& b=w.box[a]; w.area[a]=I(b[2]-b[0])*(b[3]-b[1]);
    }
    w.overflow=w.n_pass>p.cap;
}
void nms(const Params& p,Work& w) {
    w.kept.clear();
    for(int c=0;c<p.nc;++c) {
        w.idx.clear();
        for(int a:w.cand) if(w.cls[a]==c) w.idx.push_back(a);
        std::sort(w.idx.begin(),w.idx.end(),[&](int a,int b){
            return w.sq[a]!=w.sq[b]?w.sq[a]>w.sq[b]:a<b;});
        std::fill(w.alive.begin(),w.alive.begin()+w.idx.size(),1);
        for(std::size_t k=0;k<w.idx.size();++k) {
            if(!w.alive[k]) continue;
            int i=w.idx[k]; w.kept.push_back(i);
            for(std::size_t z=k+1;z<w.idx.size();++z) {
                if(!w.alive[z]) continue;
                int j=w.idx[z]; const auto& a=w.box[i]; const auto& b=w.box[j];
                I iw=std::max(0,std::min(a[2],b[2])-std::max(a[0],b[0]));
                I ih=std::max(0,std::min(a[3],b[3])-std::max(a[1],b[1]));
                I inter=iw*ih,uni=w.area[i]+w.area[j]-inter;
                if(inter>0 && p.den*inter>=p.num*uni) w.alive[z]=0;
            }
        }
    }
    if(w.kept.size()>std::size_t(p.det)) w.kept.resize(p.det);
}
void run(const Params& p,const std::vector<I>& lut,const std::vector<Anchor>& an,const Frame& f,Work& w) {
    dfl(p,lut,f,w); decode_score(p,an,f,w); nms(p,w);
}
void verify(const Params& p,const Frame& f,const Work& w) {
    std::vector<I> off,dec,nm{I(w.kept.size()),I(w.overflow)};
    for(int a=0;a<p.n;++a) {
        for(int v:w.off[a]) off.push_back(v);
        for(int v:w.box[a]) dec.push_back(v);
        dec.insert(dec.end(),{w.cls[a],w.sq[a],w.sq[a]>=p.thr?1:0});
    }
    for(int a:w.kept) {
        for(int v:w.box[a]) nm.push_back(v);
        nm.insert(nm.end(),{w.cls[a],w.sq[a],a});
    }
    for(auto pair:{std::make_pair(&off,&f.exp_off),std::make_pair(&dec,&f.exp_dec),
                   std::make_pair(&nm,&f.exp_nms)})
        if(*pair.first!=*pair.second) throw std::runtime_error("Golden checkpoint mismatch: "+f.name);
}
double ms(Clock::time_point a,Clock::time_point b) {return std::chrono::duration<double,std::milli>(b-a).count();}
void stats(std::vector<double> x) {
    std::sort(x.begin(),x.end());
    auto quant=[&](double q){double z=q*(x.size()-1); auto lo=std::size_t(z);
        auto hi=std::min(lo+1,x.size()-1); return x[lo]+(x[hi]-x[lo])*(z-lo);};
    std::cout<<"{\"count\":"<<x.size()<<",\"min_ms\":"<<x.front()
      <<",\"median_ms\":"<<quant(.5)<<",\"p95_ms\":"<<quant(.95)
      <<",\"mean_ms\":"<<std::accumulate(x.begin(),x.end(),0.0)/x.size()<<"}";
}
int main(int argc,char** argv) {try {
    if(argc!=4) throw std::runtime_error("Usage: cpu_bench VECTOR_DIR ITERATIONS WARMUP");
    int it=std::stoi(argv[2]),warm=std::stoi(argv[3]);
    if(it<1 || it>1000000 || warm<0 || warm>1000000) throw std::runtime_error("Bad iteration count");
    fs::path root=argv[1]; Params p=params(root); auto an=anchors(p); auto lut=readhex(root/"dfl_exp_lut.mem");
    if(lut.size()!=std::size_t(p.depth) || lut[0]!=32768 ||
       *std::min_element(lut.begin(),lut.end())<0 || *std::max_element(lut.begin(),lut.end())>32768)
        throw std::runtime_error("Bad LUT");
    std::vector<fs::path> dirs;
    for(const auto& e:fs::directory_iterator(root))
        if(e.is_directory() && std::regex_match(e.path().filename().string(),std::regex("frame_[0-9]+")))
            dirs.push_back(e.path());
    std::sort(dirs.begin(),dirs.end());
    std::vector<Frame> frames;
    for(const auto& dir:dirs) {
        Frame f; f.name=dir.filename().string(); auto b=readhex(dir/"in_bbox.hex"),s=readhex(dir/"in_score.hex");
        if(b.size()!=std::size_t(p.n)*64 || s.size()!=std::size_t(p.n)*p.nc ||
           *std::max_element(b.begin(),b.end())>255 || *std::max_element(s.begin(),s.end())>255)
            throw std::runtime_error("Input dimensions/range mismatch");
        f.b.assign(b.begin(),b.end());f.s.assign(s.begin(),s.end());
        f.exp_off=readhex(dir/"exp_dfl.hex");f.exp_dec=readhex(dir/"exp_decode.hex");f.exp_nms=readhex(dir/"exp_nms.hex");
        frames.push_back(std::move(f));
    }
    if(frames.empty()) throw std::runtime_error("No frames");
    Work w(p);
    for(const auto& f:frames) {run(p,lut,an,f,w);verify(p,f,w);}
    for(int r=0;r<warm;++r) for(const auto& f:frames) run(p,lut,an,f,w);
    std::vector<std::vector<double>> samples(frames.size());
    for(auto& v:samples) v.reserve(it);
    std::uint64_t checksum=0;
    // All frames remain resident. Round-robin order repeats the supplied sequence.
    for(int r=0;r<it;++r) for(std::size_t k=0;k<frames.size();++k) {
        auto t0=Clock::now();run(p,lut,an,frames[k],w);auto t1=Clock::now();
        samples[k].push_back(ms(t0,t1));
        checksum+=w.n_pass+w.kept.size()+w.off[r%p.n][0];
        // Observable output use outside the timer prevents dead-code elimination.
        for(int a:w.kept) checksum+=a+w.sq[a]+w.box[a][0];
    }
    // Stage instrumentation runs separately; do not substitute its sum for full-call latency.
    int profiles=std::min(it,100); std::vector<Profile> prof(frames.size());
    for(int r=0;r<profiles;++r) for(std::size_t k=0;k<frames.size();++k) {
        auto t0=Clock::now();dfl(p,lut,frames[k],w);auto t1=Clock::now();
        decode_score(p,an,frames[k],w);auto t2=Clock::now();nms(p,w);auto t3=Clock::now();
        prof[k].dfl+=ms(t0,t1);prof[k].decode_score_collect+=ms(t1,t2);prof[k].nms+=ms(t2,t3);
        checksum+=w.kept.size();
    }
    std::cout.precision(10);
    std::cout<<"{\"engine\":\"native_cpp_fixed_u8_single_thread\",\"golden_checkpoints\":\"all_pass\","
      <<"\"threads\":1,\"iterations_per_frame\":"<<it<<",\"warmup_per_frame\":"<<warm
      <<",\"width\":"<<p.w<<",\"height\":"<<p.h<<",\"anchors\":"<<p.n<<",\"classes\":"<<p.nc
      <<",\"max_cand\":"<<p.cap<<",\"max_det\":"<<p.det<<",\"frames\":[";
    std::vector<double> all;
    for(std::size_t k=0;k<frames.size();++k) {
        run(p,lut,an,frames[k],w);verify(p,frames[k],w);
        if(k) std::cout<<",";
        std::cout<<"{\"name\":\""<<frames[k].name<<"\",\"candidates\":"<<w.n_pass
          <<",\"retained_candidates\":"<<w.cand.size()<<",\"detections\":"<<w.kept.size()
          <<",\"overflow\":"<<(w.overflow?"true":"false")<<",\"latency\":";
        stats(samples[k]); std::cout<<",\"stage_mean_ms\":{\"dfl\":"<<prof[k].dfl/profiles
          <<",\"decode_score_collect\":"<<prof[k].decode_score_collect/profiles
          <<",\"nms\":"<<prof[k].nms/profiles<<"}}";
        all.insert(all.end(),samples[k].begin(),samples[k].end());
    }
    std::cout<<"],\"pooled_latency\":";stats(all);
    std::cout<<",\"checksum\":"<<checksum<<"}\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;} }

