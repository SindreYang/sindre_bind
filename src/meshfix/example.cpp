// 历史 MeshFix 文件读写示例，不属于正式原生绑定。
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

// 遍历两组边界点，寻找平方距离最小的点对。
//
// Args:
//     bl1: 第一组边界点。
//     bl2: 第二组边界点。
//     closest_on_bl1: 输出第一组最近点。
//     closest_on_bl2: 输出第二组最近点。
//
// Returns:
//     最小平方距离。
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

// 寻找并连接不同组件的最近边界。
//
// Args:
//     tin: 待修改网格。
//
// Returns:
//     存在待连接点对时为 true。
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


// 替换输入路径扩展名并写入输出缓冲区。
//
// Args:
//     iname: 输入路径。
//     subext: 文件名后缀。
//     oname: 调用方提供的输出缓冲区。
//     newextension: 新扩展名。
//
// Returns:
//     输出缓冲区指针。
//
// Notes:
//     历史示例，调用方须保证缓冲区容量。
char *createFilename(const char *iname, const char *subext, char *oname, const char *newextension)
{
    static char tname[2048];
    strcpy(tname, iname);
    for (int n = strlen(tname) - 1; n>0; n--) if (tname[n] == '.') { tname[n] = '\0'; break; }
    sprintf(oname, "%s%s%s", tname, subext, newextension);
    return oname;
}

// 按历史示例流程加载、修复并保存网格。
//
// Args:
//     infilename: 输入文件路径。
//     outfilename: 输出文件路径。
//     extension: 输入格式。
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




// 包装历史文件修复示例。
//
// Args:
//     infilename: 输入文件路径。
//     outfilename: 输出文件路径。
//     extension: 输入格式，默认 stl。
//
// Returns:
//     成功时为 ok，捕获异常时返回输入路径。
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
    m.doc() = "历史 MeshFix 文件修复示例。";
    m.def("mesh_fix", &test, R"doc(包装历史文件修复示例。

Args:
    infilename: 输入文件路径。
    outfilename: 输出文件路径。
    extension: 输入格式，默认 stl。

Returns:
    成功时为 ok，捕获异常时返回输入路径。)doc");
}