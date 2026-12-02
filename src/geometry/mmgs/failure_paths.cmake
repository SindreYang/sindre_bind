# 修复 MMGS 资源分配失败路径，避免继续访问不完整拓扑。
# 针对固定的 MMG 5.8.0 版本；分配失败后不尝试挽救已部分修改的拓扑。
#
# 按上游文件中的完整文本片段应用替换补丁。
# Args:
#   file: 相对 MMGS 源码目录的文件名。
#   old: 必须存在的原始文本。
#   new: 替换文本。
# Raises:
#   FATAL_ERROR: 原始文本不匹配时终止 CMake 配置。
function(sindre_mmgs_replace file old new)
  file(READ "${mmg_src}/src/mmgs/${file}" content)
  string(FIND "${content}" "${old}" match)
  if(match EQUAL -1)
    message(FATAL_ERROR "MMGS failure patch does not match: ${file}")
  endif()
  string(REPLACE "${old}" "${new}" updated "${content}")
  file(WRITE "${mmg_src}/src/mmgs/${file}" "${updated}")
endfunction()
sindre_mmgs_replace(mmgs1.c
[==[      /* Lack of memory, go to collapse step. */
      return (ns);]==]
[==[      /* Allocation failure can invalidate metric or point storage. */
      return -1;]==])

sindre_mmgs_replace(mmgs1.c
[==[        /* Lack of memory, go to collapse step. */
        MMGS_delPt(mesh,ip);
        return ns;]==]
[==[        /* Partial split may have changed adjacency. Discard the mesh. */
        return -1;]==])

sindre_mmgs_replace(split_s.c
[==[                         if ( !MMGS_delElt(mesh,iel) )  return 0;
                         return 0);]==]
[==[                         /* Allocation failure: caller discards partial mesh. */
                         return 0);]==])

sindre_mmgs_replace(libmmgs.c
[==[  if ( !MMG5_mmgs1(mesh,met,NULL) ) {
    if ( (!mesh->adja) && !MMGS_hashTria(mesh) ) {
      fprintf(stderr,"\n  ## Hashing problem. Invalid mesh.\n");
      _LIBMMG5_RETURN(mesh,met,sol,MMG5_STRONGFAILURE);
    }
    if ( !MMG5_unscaleMesh(mesh,met,NULL) )    _LIBMMG5_RETURN(mesh,met,sol,MMG5_STRONGFAILURE);
    MMGS_RETURN_AND_PACK(mesh,met,sol,MMG5_LOWFAILURE);
  }]==]
[==[  if ( !MMG5_mmgs1(mesh,met,NULL) ) {
    /* The binding never returns a partially adapted mesh. Do not traverse
       potentially inconsistent adjacency or metric arrays on this path. */
    _LIBMMG5_RETURN(mesh,met,sol,MMG5_STRONGFAILURE);
  }]==])

sindre_mmgs_replace(mmgs1.c
[==[    if ( !ier ) return -1;
  }
  if ( (mesh->info.ddebug || abs(mesh->info.imprim) > 5) && ns > 0 )]==]
[==[    if ( !ier ) { MMG5_DEL_MEM(mesh,hash.item); return -1; }
  }
  if ( (mesh->info.ddebug || abs(mesh->info.imprim) > 5) && ns > 0 )]==])

sindre_mmgs_replace(mmgs1.c
[==[                              MMGS_delPatternPts( mesh, hash);
                              return -1]==]
[==[                              MMG5_DEL_MEM(mesh,hash.item);
                              return -1]==])

# A triangle slot costs both its triangle and three adjacency indices.
# The original macro clipped growth against triangle bytes alone, exhausting
# the budget before its dependent adjacency resize. Keep the same allocation
# helpers and mesh topology logic, but budget the two arrays together.
sindre_mmgs_replace(libmmgs_private.h
[==[    MMG5_TAB_RECALLOC(mesh,mesh->tria,mesh->ntmax,wantedGap,MMG5_Tria,  \
                       "larger tria table",law);                        \
                                                                        \]==]
[==[    /* Reserve the coupled triangle and adjacency growth before either allocation. */ \
    size_t stride = sizeof(MMG5_Tria) + (mesh->adja ? 3*sizeof(MMG5_int) : 0); \
    size_t available = mesh->memMax > mesh->memCur ? mesh->memMax-mesh->memCur : 0; \
    size_t growth = (size_t)floor(wantedGap * oldSiz); \
    if (!growth) growth = 1; \
    if (growth > available/stride) growth = available/stride; \
    if (!growth) { \
      fprintf(stderr,"  ## Error: insufficient memory for coupled triangle/adjacency growth.\n"); \
      law; \
    } \
    MMG5_ADD_MEM(mesh,growth*sizeof(MMG5_Tria),"larger tria table",law); \
    MMG5_SAFE_RECALLOC(mesh->tria,oldSiz+1,oldSiz+(MMG5_int)growth+1,MMG5_Tria, \
                     "larger tria table",law); \
    mesh->ntmax = oldSiz+(MMG5_int)growth; \
 \]==])
