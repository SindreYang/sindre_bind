//
// Created by sindre on 2023/1/28.
//
#include <string>
#include <iostream>
#include <pybind11/pybind11.h>
#include "tmesh.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
using namespace T_MESH;

double closestPair(List *bl1, List *bl2, Vertex **closest_on_bl1, Vertex **closest_on_bl2)
{
    Node *n, *m;
    Vertex *v, *w;
    double adist, mindist = DBL_MAX;

    FOREACHVVVERTEX(bl1, v, n)
        FOREACHVVVERTEX(bl2, w, m)
            if ((adist = w->squaredDistance(v))<mindist)
            {
                mindist = adist;
                *closest_on_bl1 = v;
                *closest_on_bl2 = w;
            }

    return mindist;
}

bool joinClosestComponents(Basic_TMesh *tin)
{
    Vertex *v, *w, *gv, *gw;
    Triangle *t, *s;
    Node *n;
    List triList, boundary_loops, *one_loop;
    List **bloops_array;
    int i, j, numloops;

    // Mark triangles with connected component's unique ID
    i = 0;
    FOREACHVTTRIANGLE((&(tin->T)), t, n) t->info = NULL;
    FOREACHVTTRIANGLE((&(tin->T)), t, n) if (t->info == NULL)
        {
            i++;
            triList.appendHead(t);
            t->info = (void *)i;

            while (triList.numels())
            {
                t = (Triangle *)triList.popHead();
                if ((s = t->t1()) != NULL && s->info == NULL) { triList.appendHead(s); s->info = (void *)i; }
                if ((s = t->t2()) != NULL && s->info == NULL) { triList.appendHead(s); s->info = (void *)i; }
                if ((s = t->t3()) != NULL && s->info == NULL) { triList.appendHead(s); s->info = (void *)i; }
            }
        }

    if (i<2)
    {
        FOREACHVTTRIANGLE((&(tin->T)), t, n) t->info = NULL;
        //   JMesh::info("Mesh is a single component. Nothing done.");
        return false;
    }

    FOREACHVTTRIANGLE((&(tin->T)), t, n)
    {
        t->v1()->info = t->v2()->info = t->v3()->info = t->info;
    }

    FOREACHVVVERTEX((&(tin->V)), v, n) if (!IS_VISITED2(v) && v->isOnBoundary())
        {
            w = v;
            one_loop = new List;
            do
            {
                one_loop->appendHead(w); MARK_VISIT2(w);
                w = w->nextOnBoundary();
            } while (w != v);
            boundary_loops.appendHead(one_loop);
        }
    FOREACHVVVERTEX((&(tin->V)), v, n) UNMARK_VISIT2(v);

    bloops_array = (List **)boundary_loops.toArray();
    numloops = boundary_loops.numels();

    int numtris = tin->T.numels();
    double adist, mindist = DBL_MAX;

    gv = NULL;
    for (i = 0; i<numloops; i++)
        for (j = 0; j<numloops; j++)
            if (((Vertex *)bloops_array[i]->head()->data)->info != ((Vertex *)bloops_array[j]->head()->data)->info)
            {
                adist = closestPair(bloops_array[i], bloops_array[j], &v, &w);
                if (adist<mindist) { mindist = adist; gv = v; gw = w; }
            }

    if (gv != NULL) tin->joinBoundaryLoops(gv, gw, 1, 0);

    FOREACHVTTRIANGLE((&(tin->T)), t, n) t->info = NULL;
    FOREACHVVVERTEX((&(tin->V)), v, n) v->info = NULL;

    free(bloops_array);
    while ((one_loop = (List *)boundary_loops.popHead()) != NULL) delete one_loop;

    return (gv != NULL);
}


char *createFilename(const char *iname, const char *subext, char *oname, const char *newextension)
{
    static char tname[2048];
    strcpy(tname, iname);
    for (int n = strlen(tname) - 1; n>0; n--) if (tname[n] == '.') { tname[n] = '\0'; break; }
    sprintf(oname, "%s%s%s", tname, subext, newextension);
    return oname;
}

void mesh_fix(const char  *infilename, const char  *outfilename, const std::string& extension){
    TMesh::init();
    Basic_TMesh tin;
    clock_t beginning = clock(); // 开始计时
    printf("load path: %s",infilename);

    if (tin.load(infilename) != 0){
        TMesh::error("无法用load方法打开文件.\n");
        if (extension=="obj") {if(tin.loadOBJ(infilename) != 0){TMesh::error("无法用load_obj方法打开文件.\n");}}
        else if (extension=="off") {if(tin.loadOFF(infilename) != 0){TMesh::error("无法用load_off方法打开文件.\n");}}
        else if (extension=="stl") {if(tin.loadSTL(infilename) != 0){TMesh::error("无法用load_stl方法打开文件.\n");}}
        else if (extension=="ply") {if(tin.loadPLY(infilename) != 0){TMesh::error("无法用load_ply方法打开文件.\n");}}
        else {printf("load 返回i: %d \n",tin.load(infilename));TMesh::error("打不开文件啊啊啊啊啊.\n");}
    }


    //仅保留最大的组件（即具有大多数三角形）
    int sc = tin.removeSmallestComponents();
    if (sc) TMesh::warning("已删除 %d 个小组件\n",sc);

    // Fill holes
    if (tin.boundaries())
    {
        TMesh::warning("修补孔洞\n");
        tin.fillSmallBoundaries(0, true);
    }

    // 运行几何校正
    if (!tin.boundaries()) TMesh::warning("修正退化和交叉点...\n");
    if (tin.boundaries() || !tin.meshclean()) TMesh::warning("MeshFix 无法修复所有问题.\n", sc);


    TMesh::info("保存模型 ...\n");
    tin.save(outfilename);

    printf("耗时: %d ms\n", clock() - beginning);


}




std::string test(const std::string& infilename ,const std::string& outfilename, const std::string& extension="stl" ){
    system("mode con cp select=65001");
    printf("start \n");
    try{
        mesh_fix(infilename.c_str(),outfilename.c_str(),extension);
        return "ok";
    }catch(...){
        return infilename;
    }

}

// ----------------
// Python interface
// ----------------

namespace py = pybind11;

PYBIND11_MODULE(PyMeshFix, m)
{
    m.doc() = "PyCallCpp C++ MehsFix";
    m.def("mesh_fix", &test);
}