/* graph.cpp */


#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <new>
#include <limits>
#include <stdexcept>
#include "graph.h"


template <typename captype, typename tcaptype, typename flowtype>
	Graph<captype, tcaptype, flowtype>::Graph(int node_num_max, int edge_num_max, void (*err_function)(const char *))
	: node_num(0),
	  nodeptr_block(NULL),
	  error_function(err_function)
{
	if (node_num_max < 16) node_num_max = 16;
	if (edge_num_max < 16) edge_num_max = 16;
	if (edge_num_max > std::numeric_limits<int>::max()/2) throw std::overflow_error("GCO arc count overflow");

	nodes = (node*) malloc(node_num_max*sizeof(node));
	arcs = (arc*) malloc(static_cast<size_t>(2)*edge_num_max*sizeof(arc));
	if (!nodes || !arcs) { free(nodes); free(arcs); if (error_function) (*error_function)("Not enough memory!"); throw std::bad_alloc(); }

	node_last = nodes;
	node_max = nodes + node_num_max;
	arc_last = arcs;
	arc_max = arcs + 2*edge_num_max;

	maxflow_iteration = 0;
	flow = 0;
}

template <typename captype, typename tcaptype, typename flowtype>
	Graph<captype,tcaptype,flowtype>::~Graph()
{
	if (nodeptr_block)
	{
		delete nodeptr_block;
		nodeptr_block = NULL;
	}
	free(nodes);
	free(arcs);
}

template <typename captype, typename tcaptype, typename flowtype>
	void Graph<captype,tcaptype,flowtype>::reset()
{
	node_last = nodes;
	arc_last = arcs;
	node_num = 0;

	if (nodeptr_block)
	{
		delete nodeptr_block;
		nodeptr_block = NULL;
	}

	maxflow_iteration = 0;
	flow = 0;
}

template <typename captype, typename tcaptype, typename flowtype>
	void Graph<captype,tcaptype,flowtype>::reallocate_nodes(int num)
{
	int node_num_max = (int)(node_max - nodes);
	node* nodes_old = nodes;

	node_num_max += node_num_max / 2;
	if (node_num_max < node_num + num) node_num_max = node_num + num;
	node* replacement = (node*) realloc(nodes_old, node_num_max*sizeof(node));
	if (!replacement) { if (error_function) (*error_function)("Not enough memory!"); throw std::bad_alloc(); }
	nodes = replacement;

	node_last = nodes + node_num;
	node_max = nodes + node_num_max;

	if (nodes != nodes_old)
	{
		arc* a;
		for (a=arcs; a<arc_last; a++)
		{
			a->head = (node*) ((char*)a->head + (((char*) nodes) - ((char*) nodes_old)));
		}
	}
}

template <typename captype, typename tcaptype, typename flowtype>
	void Graph<captype,tcaptype,flowtype>::reallocate_arcs()
{
	int arc_num_max = (int)(arc_max - arcs);
	int arc_num = (int)(arc_last - arcs);
	arc* arcs_old = arcs;

	arc_num_max += arc_num_max / 2; if (arc_num_max & 1) arc_num_max ++;
	arc* replacement = (arc*) realloc(arcs_old, arc_num_max*sizeof(arc));
	if (!replacement) { if (error_function) (*error_function)("Not enough memory!"); throw std::bad_alloc(); }
	arcs = replacement;

	arc_last = arcs + arc_num;
	arc_max = arcs + arc_num_max;

	if (arcs != arcs_old)
	{
		node* i;
		arc* a;
		for (i=nodes; i<node_last; i++)
		{
			if (i->first) i->first = (arc*) ((char*)i->first + (((char*) arcs) - ((char*) arcs_old)));
		}
		for (a=arcs; a<arc_last; a++)
		{
			if (a->next) a->next = (arc*) ((char*)a->next + (((char*) arcs) - ((char*) arcs_old)));
			a->sister = (arc*) ((char*)a->sister + (((char*) arcs) - ((char*) arcs_old)));
		}
	}
}
