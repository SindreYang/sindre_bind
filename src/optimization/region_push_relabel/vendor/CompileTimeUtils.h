// Original compile-time layout helpers by Sameh Khamis, RegionPushRelabel v1.08.
// Reimplemented with C++17 standard library by sindre_bind.
// Original research-use terms and attribution in README.
#pragma once
#include <array>
#include <cstddef>
#include <type_traits>
#include <tuple>
#include <vector>

template<std::ptrdiff_t... V>
struct Offsets {
    inline static constexpr std::array<std::ptrdiff_t,sizeof...(V)> values{V...};
    static constexpr std::size_t size=sizeof...(V);
};
template<std::ptrdiff_t... V>
struct BlockDimensions : Offsets<V...> {
    static_assert(((V>0)&&...), "Positive block dimensions required");
    static constexpr std::size_t product=(std::size_t{1} * ... * static_cast<std::size_t>(V));
};
template<std::ptrdiff_t F,std::ptrdiff_t T,typename O>
struct Arc {
    static constexpr std::ptrdiff_t From=F, To=T;
    using Offset=O;
    static_assert(F>=0&&T>=0,"Nonnegative cell indices required");
};
template<typename... A>
struct Array {
    static_assert(sizeof...(A)>0,"A layout needs arcs");
    using First=std::tuple_element_t<0,std::tuple<A...>>;
    static constexpr std::size_t size=sizeof...(A);
    static constexpr std::size_t dim=First::Offset::size+1;
    static_assert(((A::Offset::size+1==dim)&&...),"Inconsistent arc dimensions");
    static constexpr std::size_t cells=[]{
        std::size_t n=0;
        for(auto v:std::array<std::ptrdiff_t,size>{A::From...})
            if(static_cast<std::size_t>(v)+1>n)n=static_cast<std::size_t>(v)+1;
        return n;
    }();
    static_assert(((static_cast<std::size_t>(A::To)<cells)&&...),"Invalid destination cell");
    inline static constexpr auto counts=[]{
        std::array<std::ptrdiff_t,cells> c{};
        ((++c[static_cast<std::size_t>(A::From)]),...);
        return c;
    }();
    static constexpr std::size_t max_count=[]{
        std::size_t m=0;
        for(auto c:counts)if(static_cast<std::size_t>(c)>m)m=static_cast<std::size_t>(c);
        return m;
    }();
    template<typename ArcT>
    static void append(std::vector<std::ptrdiff_t> (&offsets)[cells][dim],std::vector<std::size_t> (&to)[cells]){
        auto from=static_cast<std::size_t>(ArcT::From);
        to[from].push_back(static_cast<std::size_t>(ArcT::To));
        offsets[from][0].push_back(ArcT::To-ArcT::From);
        for(std::size_t d=1;d<dim;++d)offsets[from][d].push_back(ArcT::Offset::values[d-1]);
    }
    static void collect(std::vector<std::ptrdiff_t> (&offsets)[cells][dim],std::vector<std::size_t> (&to)[cells]){
        (append<A>(offsets,to),...);
    }
};
template<std::size_t N,std::size_t B>
struct log_n {static_assert(B>1);static constexpr std::size_t value=[]{
    std::size_t n=N,r=0;while(n>=B){n/=B;++r;}return r;
}();};
template<std::size_t A,std::size_t B>
using max_of=std::integral_constant<std::size_t,(A>B?A:B)>;

#define SINDRE_GRID_OPTION(Name) struct Name##Tag {}; template<std::size_t X> struct Name : std::integral_constant<std::size_t,X>, Name##Tag {}
SINDRE_GRID_OPTION(ThreadCount);
SINDRE_GRID_OPTION(MaxBlocksPerRegion);
SINDRE_GRID_OPTION(DischargesPerBlock);
SINDRE_GRID_OPTION(BucketDensity);
SINDRE_GRID_OPTION(BlocksPerMemoryPage);
SINDRE_GRID_OPTION(GlobalUpdateFrequency);
#undef SINDRE_GRID_OPTION

template<typename Tag,typename Default,typename... Options>
struct grid_option {using type=Default;};
template<typename Tag,typename Default,typename T,typename... Rest>
struct grid_option<Tag,Default,T,Rest...> {
    using type=std::conditional_t<std::is_base_of_v<Tag,T>,T,typename grid_option<Tag,Default,Rest...>::type>;
};
