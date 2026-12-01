// Modified by sindre_bind on 2026-12-01 for C++17 compatibility.
/////////////////////////////////////////////////////////////////////////////
// Filename: RegionPushRelabel.h
// Author:   Sameh Khamis
//
// Description: Implementation of a parallel out-of-core cache-oblivious FIFO
//              Push-Relabel algorithm for graphs of a regular (repeating)
//              edge structure, extends the work on grid graphs described
//              in Delong and Boykov, CVPR 2008
/////////////////////////////////////////////////////////////////////////////
#ifndef _REGION_PUSH_RELABEL
#define _REGION_PUSH_RELABEL

#include <mutex>
#include <condition_variable>
#include <thread>
#include <type_traits>

#include <functional>
#include <queue>
#include <list>
using namespace std;

#include "MaxflowSolver.h"
#include "MemoryManager.h"
#include "FixedArray.h"
#include "DoublyLinkedArray.h"
#include "Layout.h"

// Grid Push Relabel class: layout followed by optional tagged configuration.
template <typename CapType, typename FlowType,
	typename A0, typename A1 = void, typename A2 = void,
	typename A3 = void, typename A4 = void, typename A5 = void,
	typename A6 = void>
class RegionPushRelabel : public MaxflowSolver<size_t, CapType, FlowType>
{
private:
	// Standard C++17 configuration; only single-worker binding is validated.
    using Layout=A0;
    static_assert(std::is_base_of_v<LayoutTag, Layout>, "Layout must be the first option");
    template<typename Tag,typename Default>
    using Option=typename grid_option<Tag,Default,A1,A2,A3,A4,A5,A6>::type;
    static constexpr char THREAD_COUNT=static_cast<char>(Option<ThreadCountTag,ThreadCount<1>>::value);
    static_assert(Option<ThreadCountTag,ThreadCount<1>>::value==1,"Only one worker is currently supported");
    static constexpr size_t MAX_BLOCKS_PER_REGION=Option<MaxBlocksPerRegionTag,MaxBlocksPerRegion<Layout::OffsetVector_::size+1>>::value;
    static constexpr size_t DISCHARGES_PER_BLOCK=Option<DischargesPerBlockTag,DischargesPerBlock<Layout::NODES_PER_BLOCK*MAX_BLOCKS_PER_REGION/2>>::value;
    static constexpr size_t BUCKET_DENSITY=Option<BucketDensityTag,BucketDensity<1>>::value;
    static constexpr unsigned BLOCKS_PER_MEMORY_PAGE=Option<BlocksPerMemoryPageTag,BlocksPerMemoryPage<50>>::value;
    static constexpr size_t GLOBAL_UPDATE_FREQUENCY=Option<GlobalUpdateFrequencyTag,GlobalUpdateFrequency<200>>::value;

    // More constants
	static const size_t BUCKET_DENSITY_BITS = log_n<BUCKET_DENSITY, 2>::value;
	static const size_t MAX_RELABELS_PER_BLOCK = max_of<Layout::NODES_PER_BLOCK, DISCHARGES_PER_BLOCK>::value;
	static const size_t LOCAL_WORK_THRESHOLD = MAX_BLOCKS_PER_REGION * DISCHARGES_PER_BLOCK * GLOBAL_UPDATE_FREQUENCY;

	// Data type definitions
	typedef pair<size_t, size_t> IntegerPair;

	// Node definition
	struct Node
	{
		size_t distance;
		FlowType preflow;
		CapType residual[Layout::NODE_EDGE_COUNT];
		unsigned char cur_edge;
		unsigned char cell_index;
		unsigned short location_index;
		unsigned long boundary; // bits = Layout::block_edge_count
		bool relabel;
	};

	typedef FixedArray<unsigned, Layout::NODES_PER_BLOCK> ActiveList;

	// Block definition
	struct Block
	{
		typename ActiveList::Iterator cur_node;
		unsigned char cur_edge;
		unsigned char region_id;
		bool list_populated;
		unsigned id;
		size_t discharges;

		ActiveList active;
		Node nodes[Layout::NODES_PER_BLOCK];

		bool is_active() { return !active.empty(); }
	};

	static const MemoryManager::int64 BLOCK_SIZE = sizeof(Block);

	// Node compare function for priority queue
	struct NodeCompare
	{
		bool operator()(const Node* node1, const Node* node2) const
		{
			return node1->distance > node2->distance;
		}
	};

	// RegionWorker definition
	class RegionWorker
	{
	private:
		friend class RegionPushRelabel;

		RegionPushRelabel* graph;
		IntegerPair* relabels_list;
		IntegerPair* relabels_iter;

		FlowType flow_to_sink;
		char thread_id;
		size_t region_discharges;
		unsigned region_size;
		Block* cur_block;
		Block** cur_neighbors;

		Block* region[MAX_BLOCKS_PER_REGION];
		vector<Block*> neighbors[MAX_BLOCKS_PER_REGION];
		vector<unsigned long> boundary_mask[MAX_BLOCKS_PER_REGION][Layout::NODES_PER_CELL]; // bits = Layout::NODE_EDGE_COUNT

		deque<Node*> bucket_1[MAX_BLOCKS_PER_REGION];
		deque<Node*> bucket_2[MAX_BLOCKS_PER_REGION];
		priority_queue<Node*, deque<Node*>, NodeCompare> fixed[MAX_BLOCKS_PER_REGION];

		void find_next_relabel_distance(size_t& distance, deque<Node*>* bucket, priority_queue<Node*, deque<Node*>, NodeCompare>* fixed);

		void discharge_region();
		void gap_relabel();
		void relabel_region();
		void discharge();
		bool relabel(Node* node);
		bool is_region_discharged();

	public:
		RegionWorker(RegionPushRelabel* g, char id);
		~RegionWorker();
		void work_loop();
	};

	// Shared variables
	std::mutex active_mutex;
	DoublyLinkedArray<size_t>* active;

	std::mutex busy_mutex;
	std::condition_variable gap_cond;
	std::condition_variable work_cond;
	bool work_done;
	int busy_count;
	int gap_count;

	std::mutex data_mutex;
	size_t* label_counts;
	bool gap_found;
	vector<size_t> possible_gaps;
	unsigned* gaps;
	size_t* active_count;
	size_t max_bucket;

	// Main variables
	Layout* layout;
	MemoryManager* memory;
	char* block_owner;
	unsigned short* block_location_index;
	RegionWorker* workers[THREAD_COUNT];
	FlowType flow;
	size_t bucket_count;

	// Functions
	void update_data_sync(RegionWorker& worker);
	void update_region_sync(RegionWorker& worker);
	void wait_for_gap_relabeling();
	void wait_for_work();
	void update_block_gaps();

	void initialize_block(size_t i);
	void populated_active_list(Block* block);

	Block* load_block(size_t i);
	void unload_block(size_t i);

public:
	RegionPushRelabel(long dimensions[]);
	~RegionPushRelabel();

	void add_node(size_t unused_nnodes);
	void add_edge(size_t node_i, size_t node_j, CapType cap, CapType rev_cap);
	void add_terminal_weights(size_t node_id, FlowType src_cap, FlowType snk_cap);

	void compute_maxflow();
	FlowType get_flow();
	void add_constant_to_flow(CapType amount);
	int get_segment(size_t id);
};

// Inline functions
template <typename CapType, typename FlowType, typename A0, typename A1, typename A2, typename A3, typename A4, typename A5, typename A6>
INLINE FlowType RegionPushRelabel<CapType, FlowType, A0, A1, A2, A3, A4, A5, A6>::get_flow()
{
	return flow;
}

template <typename CapType, typename FlowType, typename A0, typename A1, typename A2, typename A3, typename A4, typename A5, typename A6>
INLINE void RegionPushRelabel<CapType, FlowType, A0, A1, A2, A3, A4, A5, A6>::add_constant_to_flow(CapType amount)
{
	flow += amount;
}

template <typename CapType, typename FlowType, typename A0, typename A1, typename A2, typename A3, typename A4, typename A5, typename A6>
INLINE void RegionPushRelabel<CapType, FlowType, A0, A1, A2, A3, A4, A5, A6>::add_node(size_t unused_nnodes)
{
	// Do nothing!
}

template <typename CapType, typename FlowType, typename A0, typename A1, typename A2, typename A3, typename A4, typename A5, typename A6>
INLINE int RegionPushRelabel<CapType, FlowType, A0, A1, A2, A3, A4, A5, A6>::get_segment(size_t id)
{
	id = layout->get_node_id(id);

	size_t bi, ni;
	layout->get_node_block_index(id, bi, ni);
	Node& node = load_block(bi)->nodes[ni];
	int segment = ((node.distance) < (gaps[bi])) ? 1 : 0;
	unload_block(bi);
	return segment;
}

template <typename CapType, typename FlowType, typename A0, typename A1, typename A2, typename A3, typename A4, typename A5, typename A6>
INLINE typename RegionPushRelabel<CapType, FlowType, A0, A1, A2, A3, A4, A5, A6>::Block* RegionPushRelabel<CapType, FlowType, A0, A1, A2, A3, A4, A5, A6>::load_block(size_t i)
{
	return (Block*)memory->add_ref(i * BLOCK_SIZE);
}

template <typename CapType, typename FlowType, typename A0, typename A1, typename A2, typename A3, typename A4, typename A5, typename A6>
INLINE void RegionPushRelabel<CapType, FlowType, A0, A1, A2, A3, A4, A5, A6>::unload_block(size_t i)
{
	memory->remove_ref(i * BLOCK_SIZE);
}

#include "RegionPushRelabel.tpl"

#endif
