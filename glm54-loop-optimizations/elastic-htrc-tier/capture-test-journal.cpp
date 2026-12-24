#include "elastic-kv-policy.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <algorithm>
using namespace ggml_elastic_kv;
int main(){
 dirty_journal j{}; j.identity=41; uint64_t id=0,rev=0;
 assert(j.changes(id,rev)==0 && id==41 && rev==0);
 assert(j.changes(id,rev)==clean);
 j.note(128001); assert(j.changes(id,rev)==128001);
 j.note(128015);j.note(128008);assert(j.changes(id,rev)==128008);
 assert(j.changes(id,rev)==clean);
 j.note(0);assert(j.changes(id,rev)==0);
 for(uint64_t i=0;i<dirty_journal::history;i++)j.note(1000+i);
 assert(j.changes(id,rev)==1000);
 for(uint64_t i=0;i<=dirty_journal::history;i++)j.note(2000+i);
 assert(j.changes(id,rev)==0);
 j.identity=42;assert(j.changes(id,rev)==0 && id==42);
 assert(first_changed_page(128000,128256,128000,64)==2000);
 assert(first_changed_page(128256,128256,128007,64)==2000);
 assert(first_changed_page(128256,128256,clean,64)==2004);
 assert(first_changed_page(128256,128000,128000,64)==2000);
 assert(first_changed_page(128256,128003,128003,64)==2000);
 assert(first_changed_page(128256,128003,clean,64)==2000);
 assert(first_changed_page(128256,128003,127999,64)==1999);
 assert(first_changed_page(128256,128256,0,64)==0);
 std::puts("PASS dirty journal and partial-leaf append/rollback/shrink contracts");
}

