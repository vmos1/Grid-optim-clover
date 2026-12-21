#ifndef _STENCIL_SIMPLE_COMPRESSOR_H_
#define _STENCIL_SIMPLE_COMPRESSOR_H_

NAMESPACE_BEGIN(Grid);

class SimpleStencilParams{
public:
  Coordinate dirichlet;
  int partialDirichlet;
  SimpleStencilParams() { partialDirichlet = 0; };
};


// On an accelerator the SIMD-direction faces of a halo exchange are gathered by one kernel and
// merged by one kernel (FaceGatherSimple below: Gather_plane_exchange_faces, MergeFaces).
// HASEN_GRID_STENCIL_FUSE_FACES=0: one kernel per face. Same buffers either way.
inline bool StencilFuseFaces(void)
{
#ifdef GRID_ACCELERATED
  static const bool fuse = [](){ const char *e = getenv("HASEN_GRID_STENCIL_FUSE_FACES"); return !(e && e[0]=='0'); }();
  return fuse;
#else
  return false;
#endif
}

// Compressors will inherit buffer management policies
// Standard comms buffer management
class FaceGatherSimple
{
public:
  static int PartialCompressionFactor(GridBase *grid) {return 1;};
  // Decompress is after merge so ok
  template<class vobj,class cobj,class compressor> 
  static void Gather_plane_simple (deviceVector<std::pair<int,int> >& table,
				   const Lattice<vobj> &rhs,
				   cobj *buffer,
				   compressor &compress,
				   int off,int so,int partial)
  {
    int num=table.size();
    std::pair<int,int> *table_v = & table[0];
    
    auto rhs_v = rhs.View(AcceleratorRead);
    accelerator_forNB( i,num, vobj::Nsimd(), {
	compress.Compress(buffer[off+table_v[i].first],rhs_v[so+table_v[i].second]);
    });
    rhs_v.ViewClose();
  }
  template<class vobj,class cobj,class compressor>
  static void Gather_plane_exchange(deviceVector<std::pair<int,int> >& table,const Lattice<vobj> &rhs,
				    std::vector<cobj *> pointers,int dimension,int plane,int cbmask,
				    compressor &compress,int type,int partial)
  {
    GRID_ASSERT( (table.size()&0x1)==0);
    int num=table.size()/2;
    int so  = plane*rhs.Grid()->_ostride[dimension]; // base offset for start of plane
    
    auto rhs_v = rhs.View(AcceleratorRead);
    auto p0=&pointers[0][0];
    auto p1=&pointers[1][0];
    auto tp=&table[0];
    auto rhs_p = &rhs_v[0];
    accelerator_forNB(j, num, vobj::Nsimd(), {
	compress.CompressExchange(p0[j],p1[j],
				  rhs_p[so+tp[2*j  ].second],
				  rhs_p[so+tp[2*j+1].second],
				  type);
    });
    rhs_v.ViewClose();
  }

  ////////////////////////////////////////////////////////////////////////////////////////
  // The faces of one halo exchange in one kernel. A face is small, and launched face by
  // face each gather and each merge costs a kernel launch. A list holds up to FusedFaces
  // faces by value (table and buffer pointers, and for a gather the compressor as it is
  // set for the face's stencil point); a kernel thread finds its face from the running
  // totals, then does for its site what the per-face kernel does.
  ////////////////////////////////////////////////////////////////////////////////////////
  enum { FusedFaces = 16 };

  template<class cobj,class compressor>
  struct ExchangeFaceList {
    int nface;
    int start[FusedFaces+1];                       // first kernel index of each face
    const std::pair<int,int> *table[FusedFaces];
    int   so[FusedFaces];
    cobj *p0[FusedFaces];
    cobj *p1[FusedFaces];
    int   type[FusedFaces];
    alignas(compressor) unsigned char raw[FusedFaces*sizeof(compressor)];
    accelerator_inline const compressor & compress(int f) const { return reinterpret_cast<const compressor *>(raw)[f]; }
    bool Full(void) const { return nface==FusedFaces; }
    void Add(deviceVector<std::pair<int,int> >& tbl,int _so,std::vector<cobj *> &pointers,int _type,const compressor &c)
    {
      GRID_ASSERT( nface < FusedFaces );
      GRID_ASSERT( (tbl.size()&0x1)==0);
      int f = nface;
      if ( f==0 ) start[0]=0;
      start[f+1] = start[f] + tbl.size()/2;
      table[f] = &tbl[0];
      so[f]    = _so;
      p0[f]    = &pointers[0][0];
      p1[f]    = &pointers[1][0];
      type[f]  = _type;
      memcpy(raw+f*sizeof(compressor),(const void *)&c,sizeof(compressor));
      nface++;
    }
  };

  template<class vobj,class cobj,class compressor>
  static void Gather_plane_exchange_faces(const Lattice<vobj> &rhs,const ExchangeFaceList<cobj,compressor> &faces)
  {
    if ( faces.nface==0 ) return;
    int num = faces.start[faces.nface];
    auto rhs_v = rhs.View(AcceleratorRead);
    auto rhs_p = &rhs_v[0];
    accelerator_forNB(i, num, vobj::Nsimd(), {
	int f = 0;
	while ( (int)i >= faces.start[f+1] ) f++;
	int j = (int)i - faces.start[f];
	auto tp = faces.table[f];
	int so = faces.so[f];
	faces.compress(f).CompressExchange(faces.p0[f][j],faces.p1[f][j],
					   rhs_p[so+tp[2*j  ].second],
					   rhs_p[so+tp[2*j+1].second],
					   faces.type[f]);
    });
    rhs_v.ViewClose();
  }

  template<class cobj>
  struct MergeFaceList {
    int nface;
    int start[FusedFaces+1];
    cobj *mp[FusedFaces];
    cobj *vp0[FusedFaces];
    cobj *vp1[FusedFaces];
    int   type[FusedFaces];
  };

  template<class decompressor,class Merger>
  static void MergeFaces(decompressor decompress,std::vector<Merger> &mm)
  {
    typedef typename std::remove_reference<decltype(mm[0].mpointer[0])>::type cobj;
    for(int i0=0;i0<mm.size();i0+=FusedFaces){
      MergeFaceList<cobj> faces;
      faces.nface = 0;
      faces.start[0] = 0;
      for(int i=i0;i<mm.size() && faces.nface<FusedFaces;i++){
	int f = faces.nface;
	faces.start[f+1] = faces.start[f] + mm[i].buffer_size/2;
	faces.mp[f]   = &mm[i].mpointer[0];
	faces.vp0[f]  = &mm[i].vpointers[0][0];
	faces.vp1[f]  = &mm[i].vpointers[1][0];
	faces.type[f] = mm[i].type;
	faces.nface++;
      }
      int num = faces.start[faces.nface];
      accelerator_forNB(o,num,Merger::Nsimd,{
	  int f = 0;
	  while ( (int)o >= faces.start[f+1] ) f++;
	  int k = (int)o - faces.start[f];
	  decompress.Exchange(faces.mp[f][2*k],faces.mp[f][2*k+1],faces.vp0[f][k],faces.vp1[f][k],faces.type[f]);
      });
    }
  }

  template<class decompressor,class Decompression>
  static void DecompressFace(decompressor decompress,Decompression &dd)
  {
    auto kp = dd.kernel_p;
    auto mp = dd.mpi_p;
    accelerator_forNB(o,dd.buffer_size,1,{
      decompress.Decompress(kp[o],mp[o]);
    });
  }
  template<class decompressor,class Merger>
  static void MergeFace(decompressor decompress,Merger &mm)
  {
    auto mp = &mm.mpointer[0];
    auto vp0= &mm.vpointers[0][0];
    auto vp1= &mm.vpointers[1][0];
    auto type= mm.type;
    accelerator_forNB(o,mm.buffer_size/2,Merger::Nsimd,{
	decompress.Exchange(mp[2*o],mp[2*o+1],vp0[o],vp1[o],type);
    });
  }
};

////////////////////////////////////
// Wilson compressor will add alternate policies for Dirichlet
// and possibly partial Dirichlet for DWF
////////////////////////////////////

template<class vobj,class FaceGather>
class SimpleCompressorGather : public FaceGather {
public:
  void Point(int) {};
  accelerator_inline int  CommDatumSize(void) const { return sizeof(vobj); }
  accelerator_inline bool DecompressionStep(void) const { return false; }
  accelerator_inline void Compress(vobj &buf,const vobj &in) const {
    coalescedWrite(buf,coalescedRead(in));
  }
  accelerator_inline void Exchange(vobj &mp0,vobj &mp1,vobj &vp0,vobj &vp1,Integer type) const {
#ifdef GRID_SIMT
    exchangeSIMT(mp0,mp1,vp0,vp1,type);
#else
    exchange(mp0,mp1,vp0,vp1,type);
#endif
  }
  accelerator_inline void Decompress(vobj &out,vobj &in) const {  };
  accelerator_inline void CompressExchange(vobj &out0,vobj &out1,const vobj &in0,const vobj &in1,int type) const {
#ifdef GRID_SIMT
    exchangeSIMT(out0,out1,in0,in1,type);
#else
    exchange(out0,out1,in0,in1,type);
#endif
  }
  // For cshift. Cshift should drop compressor coupling altogether 
  // because I had to decouple the code from the Stencil anyway
  accelerator_inline vobj operator() (const vobj &arg) const {
    return arg;
  }
};

// Standard compressor never needs dirichlet.
//
// Get away with a local period wrap and rely on dirac operator to use a zero gauge link as it is faster
//
// Compressors that inherit Dirichlet and Non-dirichlet behaviour.
//
// Currently run-time behaviour through StencilParameters paramaters, p.dirichlet
// combined with the FaceGatherSimple behaviour

template <class vobj> using SimpleCompressor = SimpleCompressorGather<vobj,FaceGatherSimple>;
//template <class vobj> using SimpleCompressorDirichlet = SimpleCompressorGather<vobj,FaceGatherDirichlet>;

NAMESPACE_END(Grid);

#endif
