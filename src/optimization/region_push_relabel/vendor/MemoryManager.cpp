// Based on RegionPushRelabel v1.08 by Sameh Khamis; see README.
// Modified by sindre_bind on 2026-12-01.
#include "MemoryManager.h"
#include <limits>
#include <stdexcept>
#include <algorithm>
MemoryManager::MemoryManager(int64 space,int64 size,int count):page_size(size),space_size(space){
    if(space<=0||size<=0||count<=0)throw std::invalid_argument("Invalid paging dimensions");
    int64 pages=1+(space-1)/size;
    if(pages>std::numeric_limits<int>::max())throw std::overflow_error("Too many paging blocks");
    page_table.assign(static_cast<size_t>(pages),PAGE_NOT_FOUND);
    mapped_before.assign(static_cast<size_t>(pages),0);
    resident.resize(static_cast<size_t>(std::min<int64>(count,pages)));
    for(auto& p:resident)p.addr=std::make_unique<char[]>(static_cast<size_t>(size));
    handle.reset(std::tmpfile());
    if(!handle)throw std::runtime_error("Cannot create temporary paging file");
}
void MemoryManager::seek(int64 offset){
#ifdef _WIN32
    if(_fseeki64(handle.get(),offset,SEEK_SET)!=0)
#else
    if(fseeko(handle.get(),static_cast<off_t>(offset),SEEK_SET)!=0)
#endif
        throw std::runtime_error("Paging seek failed");
}
void MemoryManager::map(ResidentPage* p){
    seek(static_cast<int64>(p->page_id)*page_size);
    if(std::fread(p->addr.get(),1,static_cast<size_t>(page_size),handle.get())!=static_cast<size_t>(page_size))
        throw std::runtime_error("Paging read failed");
}
void MemoryManager::unmap(ResidentPage* p){
    seek(static_cast<int64>(p->page_id)*page_size);
    if(std::fwrite(p->addr.get(),1,static_cast<size_t>(page_size),handle.get())!=static_cast<size_t>(page_size))
        throw std::runtime_error("Paging write failed");
}
void* MemoryManager::add_ref(int64 addr){
    if(addr<0||addr>=space_size)throw std::out_of_range("Invalid paging address");
    int id=static_cast<int>(addr/page_size);
    int rid=page_table[id];
    if(rid==PAGE_NOT_FOUND){
        auto oldest=std::numeric_limits<std::uint64_t>::max();
        for(size_t i=0;i<resident.size();++i){
            if(resident[i].page_id==PAGE_NOT_FOUND){rid=static_cast<int>(i);break;}
            if(resident[i].ref_count==0&&resident[i].lru_timestamp<oldest){rid=static_cast<int>(i);oldest=resident[i].lru_timestamp;}
        }
        if(rid==PAGE_NOT_FOUND){
            if(resident.size()>=static_cast<size_t>(std::numeric_limits<int>::max()))throw std::overflow_error("Too many resident pages");
            rid=static_cast<int>(resident.size());resident.emplace_back();
            resident.back().addr=std::make_unique<char[]>(static_cast<size_t>(page_size));
        }
        auto& p=resident[rid];
        if(p.page_id!=PAGE_NOT_FOUND){unmap(&p);page_table[p.page_id]=PAGE_NOT_FOUND;}
        p.page_id=id;p.ref_count=0;
        if(mapped_before[id])map(&p);
        page_table[id]=rid;mapped_before[id]=1;
    }
    auto& p=resident[rid];++p.ref_count;p.lru_timestamp=++timestamp;
    return p.addr.get()+(addr%page_size);
}
void MemoryManager::remove_ref(int64 addr){
    if(addr<0||addr>=space_size)throw std::out_of_range("Invalid paging address");
    int rid=page_table[static_cast<size_t>(addr/page_size)];
    if(rid!=PAGE_NOT_FOUND){auto& p=resident[rid];if(p.ref_count>0)--p.ref_count;p.lru_timestamp=++timestamp;}
}
