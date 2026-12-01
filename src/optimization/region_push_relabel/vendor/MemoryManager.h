// Based on the RegionPushRelabel v1.08 paging manager by Sameh Khamis.
// Modified by sindre_bind on 2026-12-01: RAII, anonymous temporary file and checked I/O.
// Original research-use terms and attribution in README.
#ifndef SINDRE_REGION_MEMORY_MANAGER_H
#define SINDRE_REGION_MEMORY_MANAGER_H
#include <cstdio>
#include <cstdint>
#include <memory>
#include <vector>
#include <deque>
class MemoryManager {
public:
    using int64 = std::int64_t;
    static constexpr int PAGE_NOT_FOUND=-1;
private:
    struct ResidentPage {
        std::unique_ptr<char[]> addr;
        int ref_count=0;
        std::uint64_t lru_timestamp=0;
        int page_id=PAGE_NOT_FOUND;
    };
    std::unique_ptr<FILE,decltype(&std::fclose)> handle{nullptr,&std::fclose};
    std::vector<int> page_table;
    std::vector<unsigned char> mapped_before;
    int64 page_size;
    int64 space_size;
    std::uint64_t timestamp=0;
    std::deque<ResidentPage> resident;
    void seek(int64 offset);
    void map(ResidentPage* page);
    void unmap(ResidentPage* page);
public:
    MemoryManager(int64 space_size,int64 page_size,int resident_page_count);
    ~MemoryManager()=default;
    void* add_ref(int64 addr);
    void remove_ref(int64 addr);
};
#endif
