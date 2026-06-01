#!/bin/csh

set datadic = `pwd`
set outdata = './ufd/'
mkdir -p $outdata

echo "Data directory: $datadic"

foreach data ( *cgUF )
echo "Converting... ${data}"
uf2sweep.prm "${data}"
swp2uf.prm

rm -f swp*PPI_v1  
rm -f cat*
end

if ( -d "$outdata" ) then
mv *ufd.*.tape "${outdata}"
endif
