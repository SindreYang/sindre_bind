// Adapted from mmgpy src/bindings/mmgs.cpp at e0d9aed68e870268536e8f1ea7d1709ed7653b81; see LICENSE.mmgpy.
#pragma once
#include <unordered_map>
#include <string>
#include <stdexcept>
#include <cmath>
enum class ParamType { Double, Integer };
struct ParamInfo { int param_type; ParamType type; };
static void set_mesh_options_surface(MMG5_pMesh mesh, MMG5_pSol met, const py::dict& options) {
  const std::unordered_map<std::string, ParamInfo> param_map = {
      {"hmin", {MMGS_DPARAM_hmin, ParamType::Double}},
      {"hmax", {MMGS_DPARAM_hmax, ParamType::Double}},
      {"hsiz", {MMGS_DPARAM_hsiz, ParamType::Double}},
      {"hausd", {MMGS_DPARAM_hausd, ParamType::Double}},
      {"hgrad", {MMGS_DPARAM_hgrad, ParamType::Double}},
      {"ar", {MMGS_DPARAM_angleDetection, ParamType::Double}},
      {"angle", {MMGS_IPARAM_angle, ParamType::Integer}},
      {"noinsert", {MMGS_IPARAM_noinsert, ParamType::Integer}},
      {"noswap", {MMGS_IPARAM_noswap, ParamType::Integer}},
      {"nomove", {MMGS_IPARAM_nomove, ParamType::Integer}},
      {"anisosize", {MMGS_IPARAM_anisosize, ParamType::Integer}},
      {"verbose", {MMGS_IPARAM_verbose, ParamType::Integer}},
      {"mem", {MMGS_IPARAM_mem, ParamType::Integer}},
  };
  for(auto item:options) {
    const std::string key=py::str(item.first);
    auto it=param_map.find(key);
    if(it==param_map.end()) throw py::value_error("Unknown MMGS option: "+key);
    bool ok=false;
    if(it->second.type==ParamType::Double) {
      double value=py::cast<double>(item.second);
      if(!std::isfinite(value)||value<=0||value>1e100||
         (key=="ar"&&value>=180)||(key=="hgrad"&&value<1))
        throw py::value_error("Invalid MMGS option: "+key);
      ok=MMGS_Set_dparameter(mesh,met,it->second.param_type,value);
    } else {
      int value=py::cast<int>(item.second);
      if((key=="mem"&&(value<64||value>32768))||(key=="verbose"&&value!=-1)||
         (key!="mem"&&key!="verbose"&&value!=0&&value!=1))
        throw py::value_error("Invalid MMGS option: "+key);
      ok=MMGS_Set_iparameter(mesh,met,it->second.param_type,value);
    }
    if(!ok) throw std::runtime_error("Failed to set MMGS option: "+key);
  }
}
