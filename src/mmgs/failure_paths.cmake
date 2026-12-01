# Targeted failure propagation patch, pinned MMG 5.8.0.
# Do not attempt to salvage partially modified topology after allocation failure.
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
