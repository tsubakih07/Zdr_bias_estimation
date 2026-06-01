"""
This code estimates Zdr bias time series from radar volume scan data using 
Z-Zdr consistency (weak rain method) based on raindrop scattering model.
The code processes multiple radar volume scan files in a specified input
directory (indir), extracts relevant data below a defined melting level height,
and calculates Zdr bias for each volume scan.
The results are visualized as time series plots and 2D histograms.
---
input: ufd.XXXX.tape radar data files
output: Time series plots and 2D histograms of Zdr bias
"""
#%%
import os
import pyart
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from datetime import datetime as dt
from matplotlib.dates import DateFormatter
from scipy.stats import binned_statistic_2d
#%%
indir = '/mnt/d/Chanthu/Radar/dataRAW/CG/ufd/'
outdir = '../img_tmp/'
os.makedirs(outdir, exist_ok=True)

files = os.listdir(indir)

### use only from 0000-1500 UTC 
# files = [f for f in files if int(f.split('_')[1]) < 1500]
print('Radar volume scan data number: ' + str(len(files)))

### set reference level to extract data below melting level height (m)
### Note: avoid choosing altitudes where the bright-band signature 
###       in Zdr is apparent!
reference_level = 3500.


def smooth_phdp(radar):
    ### smooth phidp field by three times rolling mean along range
    ### filter ρhv < 0.98
    filter = pyart.correct.GateFilter(radar)
    filter.exclude_below('cross_correlation_ratio', 0.98)
    data = radar.fields['differential_phase']['data']
    data_masked = np.ma.masked_where(filter.gate_excluded, data)
    df = pd.DataFrame(data_masked)
    df = df.T.rolling(window=25, center=True, min_periods=5).mean()
    df = df.T.rolling(window=25, center=True, min_periods=5).mean()
    df = df.T.rolling(window=25, center=True, min_periods=5).mean()
    df0 = (df.T - df.T.iloc[0])
    dict = radar.fields['differential_phase']
    dict['data'] = df0.values
    radar.add_field('differential_phase', dict, replace_existing=True)
    return radar


def zdr_model(zhh=np.arange(0, 60.0, 0.5)):
    ### Get Zdr values from Z-Zdr consistency derived from raindrop
    ### scattering model used by Japanese XRAIN (X-band radar) Calibration
    D1 = 0.0878
    D2 = 0.254
    zdr_f = D1 * (10 ** (zhh / 10)) ** D2
    return zdr_f


def get_bin_edges(bin_centers):
    ### get bin edges from bin centers
    dc = bin_centers[1] - bin_centers[0]
    bin_edges = np.concatenate((
        [bin_centers[0] - dc / 2],
        bin_centers[:-1] + dc / 2,
        [bin_centers[-1] + dc / 2]
    ))
    return bin_edges


def detect_ML(radar):
    swp = np.where(radar.fixed_angle['data'] > 5)[0]
    sweeps = radar.extract_sweeps(swp)
    eleno = sweeps.fixed_angle['data'].size + 1
    data = sweeps.fields['differential_reflectivity']['data'].reshape(eleno, -1, sweeps.ngates)
    prof = data.mean(axis=1)
    plt.plot(prof.T)
    plt.legend(sweeps.fixed_angle['data'].astype(int))
    return prof


#%%
Zh_bin_center = np.arange(15, 25 + 1e-5, 0.5)
Zdr_bin_center = np.linspace(-10, 10, 401)
Zh_bin = get_bin_edges(Zh_bin_center)
Zdr_bin = get_bin_edges(Zdr_bin_center)

zh_f = np.arange(0, 60.0, 0.5)
zdr_f = zdr_model()

model = 0.178
zdr_ref = [model] * len(Zh_bin_center)

data      = np.zeros((len(files), len(Zh_bin_center)))  # mode based bias
data_med  = np.zeros((len(files), len(Zh_bin_center)))  # ★ median based bias
dtlist    = []
datanum   = []
dataznr   = []
dataratio = []
zh_all  = []   # ★ accumulate Zh data from all files
zdr_all = []   # ★ accumulate Zdr data from all files

i = 0
for filename in files:

    print(f"Processing {i}/ {len(files)}:{filename}")

    radar = pyart.io.read(indir + filename)

    if 'ufd' in filename:
        outname = '20' + filename.split('.')[1][1:]
        tdatetime = dt.strptime(outname, '%Y%m%d%H%M%S')
    else:
        outname = filename[:-13]
        tdatetime = dt.strptime(outname, '%Y%m%d_%H%M')
    tstr = tdatetime.strftime('%Y/%m/%d %H:%M UTC')

    ### extract sweep data ( ele > 1° to avoid ground clutter)
    swp = np.where(radar.fixed_angle['data'] > 1)[0] #[:1]
    swp_angs = radar.fixed_angle['data']
    
    ### or, manually specify sweep number below
    # swp = [11, 12, 13, 14]  # specify sweep number to extract (0-based index)

    print('Using the following sweeps:')
    print(radar.fixed_angle['data'][swp])
    sweeps = radar.extract_sweeps(swp)

    gatefilter = pyart.correct.GateFilter(sweeps)
    ### remove noise
    gatefilter.exclude_below('cross_correlation_ratio', 0.98)
    ### extract 15 dBZ < Zhh < 25 dBZ (only light rain)
    gatefilter.exclude_below('reflectivity', 15)
    gatefilter.exclude_above('reflectivity', 25)
    ### remove extreme Zdr signatures
    gatefilter.exclude_below('differential_reflectivity', -5)
    gatefilter.exclude_above('differential_reflectivity', 5)

    ### smooth phidp
    sweeps = smooth_phdp(sweeps)
    ### avoid Adp effect (Phdp > 15)
    gatefilter.exclude_above('differential_phase',15.)
    
    ### extract data below reference level (data from raindrop only)
    for s in swp:
        _, _, alt = radar.get_gate_lat_lon_alt(s) # get gate altitude
        if s == swp[0]:
            alt0 = alt
        else:
            alt0 = np.append(alt0, alt, axis=0)
    alt_dict = pyart.config.get_metadata(sweeps)
    alt_dict['data'] = alt0
    sweeps.add_field('altitude', alt_dict)
    gatefilter.exclude_above('altitude', reference_level)

    ### get data Zhh & Zdr
    zhh_raw = sweeps.fields['reflectivity']['data']
    zdr_raw = sweeps.fields['differential_reflectivity']['data']
    ### apply gatefilter mask
    zhh_masked = np.ma.masked_where(gatefilter.gate_excluded, zhh_raw)
    zdr_masked = np.ma.masked_where(gatefilter.gate_excluded, zdr_raw)
    zhh_masked = zhh_masked.filled(np.nan)
    zdr_masked = zdr_masked.filled(np.nan)

    ### ================================================================= ### 
    
    ### get Zhh near radar (range < 10 km) --- wet radome effect indicator
    znr = np.nanmean(zhh_masked[:,sweeps.range['data'] < 10000])
    
    ### get ratio of Z > 30 dBZ ---- scanned area dominated by heavy rain?
    z30 = np.count_nonzero(zhh_raw > 30.)
    ratio = z30/ zhh_raw.size *100.
    
    ### exclude near radar gate (r < 3000 m)
    ### to avoid differential T/R tube recovery near radar 
    zhh_masked[:,sweeps.range['data'] < 3000] = np.nan
    zdr_masked[:,sweeps.range['data'] < 3000] = np.nan
    
    ### ================================================================= ### 

    if np.isnan(zhh_masked).all() or np.isnan(zdr_masked).all():
        print('No valid data after masking for this volume scan. Filling NaN...')
        data[i]     = np.nan
        data_med[i] = np.nan          # ★
        dtlist    = dtlist    + [tdatetime]
        datanum   = datanum   + [0]
        dataznr   = dataznr   + [np.nan]
        dataratio = dataratio + [np.nan]
        i += 1
        continue

    # ----- 2D histogram (mode) ---------------------------------------- #
    g = plt.hist2d(zhh_masked.ravel(), zdr_masked.ravel(),
                   bins=[Zh_bin, Zdr_bin])
    bincount  = g[0]
    
    ### fill NaN for bins with no data to avoid issues in mode calculation
    # bincount = np.where(bincount == 0, np.nan, bincount)
    mode_indx = np.nanargmax(bincount,axis=1)
    mode      = Zdr_bin_center[mode_indx]
    if 0 in np.sum(bincount, axis=1):
        mask_bin = np.sum(bincount, axis=1) != 0
        mode = np.where(mask_bin, mode, np.nan)  # Zhh bins with no data will have NaN mode

    # ----- median per Zh bin ------------------------------------------ #
    zh_flat  = zhh_masked.ravel()
    zdr_flat = zdr_masked.ravel()
    valid    = ~np.isnan(zh_flat) & ~np.isnan(zdr_flat)

    # ★ binned_statistic is used here to calculate median Zdr for each Zh bin
    median_per_bin, _, _, _ = binned_statistic_2d(    
        x=zh_flat[valid],
        y=np.zeros(valid.sum()),                   # dummy y values (1 bin in y direction)
        values=zdr_flat[valid],
        statistic='median',
        bins=[Zh_bin, [-0.5, 0.5]]                 # y direction has only 1 bin
    )
    median_per_bin = median_per_bin[:, 0]          # shape: (n_Zh_bins,)

    # ----- Calculate bias --------------------------------------------- #
    # bias = - (zdr_model(Zh_bin_label) - mode)      # based on Masuda (for XRAIN)      
    bias        = -(zdr_ref - mode)                # mode based bias
    bias_median = -(zdr_ref - median_per_bin)      # ★ median based bias

    num = np.log10(bincount.sum())

    zh_all.append(zh_flat[valid])    # ★
    zdr_all.append(zdr_flat[valid])  # ★

    if i == 0:
        accum = bincount
    else:
        accum = accum + bincount

    data[i]     = bias
    data_med[i] = bias_median                      # ★
    dtlist    = dtlist    + [tdatetime]
    datanum   = datanum   + [num]
    dataznr   = dataznr   + [znr]
    dataratio = dataratio + [ratio]

    i += 1

#%% ============== plot starts here ================== ###
### plot time series
"""
This time series plot is to evaluate temporal fluctuations of Zdr bias.
If the fluctuation deviates significantly (i.e., one sigma from temporal Zdr mean),
consider removing the volume scans marked by x from your analysis.
"""
fig = plt.figure(figsize=(10,10),facecolor='white')
plt.rcParams["font.size"] = 13

ax = fig.add_subplot(2, 1, 1)
cols = Zh_bin_center    
df = pd.DataFrame(data, columns=cols)
df['Date_Time'] = pd.to_datetime(dtlist)
df = df.set_index("Date_Time")

cmap = plt.get_cmap('Spectral_r').copy()
df.plot(ax=ax,legend=False,linewidth=.1)    # for each dBZ bin
df.mean(axis=1).plot(ax=ax,linewidth=1,c='k',marker='o',label='bias')

### plot median based bias
df_med = pd.DataFrame(data_med, columns=cols)
df_med['Date_Time'] = pd.to_datetime(dtlist)
df_med = df_med.set_index("Date_Time")
df_med.mean(axis=1).plot(ax=ax,linewidth=1,c='b',marker='x',
                         label='bias_median')  # ★

### temporal mean and std for whole period
df['mean']= df.mean(axis=1)
df['median']= df_med.mean(axis=1)  # ★
mean = [df['mean'].mean()]*len(df)
std = df['mean'].std()
med = [df['median'].mean()]*len(df)  # ★

### mode method
line1, = ax.plot(df.index, mean, 'tomato',label='temporal mean (mode method)')
fill1 = ax.fill_between(df.index, np.array(mean) - 0.2, np.array(mean) + 0.2, color='tomato', alpha=0.2,label='± 0.2 dB')  # ★

### median method
line2, = ax.plot(df.index, med, 'c',label='temporal mean (median method)')
fill2 = ax.fill_between(df.index, np.array(med) - 0.2, np.array(med) + 0.2, color='c', alpha=0.2,label='± 0.2 dB')  # ★

### examine bad data quality period
mask = df.index[abs(df['mean'] - mean) > 0.2]
mask_med = df.index[abs(df['median'] - med) > 0.2]
ax.scatter(mask, [ax.get_ylim()[0]]*len(mask),marker='x',linewidths=2,s=50,c='k')
ax.scatter(mask_med, [ax.get_ylim()[0]]*len(mask_med),marker='x',linewidths=2,s=50,c='b')

angles = [f'{ang:.1f}°' for ang in swp_angs[swp]]
if len(angles) >= 2:
    angles = angles[0] + ' ~ ' + angles[-1]
    
plt.title(f"$Z_{{DR}}$ Bias: {angles} {tdatetime.strftime('%Y/%m/%d UTC')}",
          fontsize=15)
plt.axhline(0, color='k', linestyle='-',linewidth=1.)
ax.set_xlabel('')
ax.axes.xaxis.set_ticklabels([])
ax.grid()

ax.legend(handles=[line1, line2], loc='upper right')


### plot data number
ax2 = fig.add_subplot(2, 1, 2)
df['Data_N'] = datanum
df['Data_N'].plot(ax=ax2,c='r',marker='.')
# ax2.set_xlim([dt(2021,9,12,0,00),dt(2021,9,12,14,00)])
# ax2.set_ylim([4.5,5.])
ax2.set_ylabel('$log_{10}$(N)')
plt.title('Data Number',fontsize=15)
ax2.set_xlabel('')
ax2.axes.xaxis.set_ticklabels([])
ax2.grid()
plt.subplots_adjust(top=0.95)



#### below is optional plots ####
# ### plot Znr
# ax3 = fig.add_subplot(4, 1, 3)
# df['Znr'] = dataznr
# df['Znr'].plot(ax=ax3,c='dodgerblue',marker='.')
# # ax3.set_xlim([dt(2021,9,12,0,00),dt(2021,9,12,14,00)])
# ax3.set_xlabel('')
# ax3.axes.xaxis.set_ticklabels([])
# ax3.set_ylabel('dBZ')
# plt.title('Reflectivity near radar (r < 10 km) $Z_{NR}$',fontsize=15)
# ax3.grid()

# ### plot Z > 30 dBZ (%)
# ax4 = fig.add_subplot(4, 1, 4)
# df['ratio30'] = dataratio
# df['ratio30'].plot(ax=ax4,c='orange',marker='.')
# # ax4.set_xlim([dt(2021,9,12,0,00),dt(2021,9,12,14,00)])
# # ax4.set_ylim([4.5,5.])
# ax4.set_ylabel('ratio (%)')
# plt.title('Ratio [%] of $Z_{HH} > 30 dBZ$ gates',fontsize=15)
# ax4.grid()



### show analysis period
# st1=pd.Timestamp(2021,9,12,4,00)
# et1=pd.Timestamp(2021,9,12,6,30)
# st2=pd.Timestamp(2021,9,12,6,30)
# et2=pd.Timestamp(2021,9,12,9,00)

# for a in [ax,ax2]:
#     a.axvspan(st1,et1,color='hotpink',zorder=0,alpha=0.1)
#     a.axvspan(st2,et2,color='mediumpurple',zorder=0,alpha=0.1)
#     a.set_xlim([pd.Timestamp(2021,9,12,0,00),pd.Timestamp(2021,9,12,12,00)])


ax2.xaxis.set_major_formatter(DateFormatter('%H:00'))
ax2.set_xlabel('Time (UTC)')
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0,ha='center')

fig.savefig(f'{outdir}Timeseries_Bias_Zh-Zdr_multipanels.png',dpi=300,bbox_inches='tight')
plt.show()


# %% 
### plot meshgrid (2d hist)
fig = plt.figure(facecolor='white', figsize=(6,5))

cmap = plt.get_cmap('Spectral_r').copy()
ax = fig.add_subplot(111)

x, y = np.meshgrid(Zh_bin_center, Zdr_bin_center)
hist = ax.pcolormesh(x, y, accum.T, cmap=cmap, shading='auto', norm=mpl.colors.LogNorm())
fig.colorbar(hist, ax=ax)

### get mode from accumulated histogram
indx = accum.argmax(axis=1)
mode = Zdr_bin_center[indx]

### ★ get median from ALL files accumulated data
zh_all_flat  = np.concatenate(zh_all)    # ★ 
zdr_all_flat = np.concatenate(zdr_all)   # ★ 

median_accum, _, _, _ = binned_statistic_2d(
    x=zh_all_flat,
    y=np.zeros(len(zh_all_flat)),         # dummy y
    values=zdr_all_flat,
    statistic='median',
    bins=[Zh_bin, [-10, 10]]
)
median_accum = median_accum[:, 0]         # shape: (n_Zh_bins,)  ★

### bias from mode (accumulated)
bias     = -(zdr_ref - mode)
bias_avg = bias.mean()

### ★ bias from median (accumulated)
bias_median_accum     = -(zdr_ref - median_accum)
bias_median_accum_avg = bias_median_accum.mean()

ax.plot(Zh_bin_center, zdr_ref, color='k', linestyle='--', label='model')
ax.axhline(0, color='gray', linestyle='-', linewidth=1.5)
ax.scatter(Zh_bin_center, mode,          label='mode',   marker='+', c='k', zorder=3)
ax.scatter(Zh_bin_center, median_accum,  label='median', marker='x', c='b', zorder=3)  # ★


plt.title(
    f"Estimated $Z_{{DR}}$ bias:  {angles}\n"+"mode = ${:.2f}$ dB,  median = ${:.2f}$ dB".format(bias_avg, bias_median_accum_avg),  # ★
    ha='center', fontsize=13
)

plt.xlabel('Z$_{H}$ in dBZ')
plt.ylabel('Z$_{DR}$ in dB')
plt.xlim([14.5, 25.5])
plt.ylim([-5, 5])
plt.legend()
plt.grid()

fig.savefig(f'{outdir}All-Bias_Zh-Zdr.png', dpi=300, bbox_inches='tight')
plt.show()
plt.close()

#%% 1D hist
fig = plt.figure(facecolor='white', figsize=(6,6))
adata = accum.sum(axis=0)

plt.bar(Zdr_bin_center,adata,width=0.1,align='edge',color='skyblue')
plt.xlim([-5,5])
plt.vlines(0,0,adata.max(),color='k',linestyle='-')
# plt.legend()
plt.xlabel('Z$_{DR}$ in dB')
plt.ylabel('Counts')
plt.title('1D Histogram of Z$_{DR}$')
fig.savefig(f'{outdir}All-Bias_1D-hist.png',dpi=300,bbox_inches='tight')
plt.show()
plt.close()

# %%
### plot time series (only mean for all Zh bins)
fig = plt.figure(figsize=(10,10),facecolor='white')
plt.rcParams["font.size"] = 13

ax = fig.add_subplot(2, 1, 1)
cols = Zh_bin_center    
df = pd.DataFrame(data, columns=cols)
df['Date_Time'] = pd.to_datetime(dtlist)
df = df.set_index("Date_Time")

cmap = plt.get_cmap('Spectral_r').copy()
df.mean(axis=1).plot(ax=ax,linewidth=1,c='k',marker='o',label='bias')

### plot median based bias
df_med = pd.DataFrame(data_med, columns=cols)
df_med['Date_Time'] = pd.to_datetime(dtlist)
df_med = df_med.set_index("Date_Time")
df_med.mean(axis=1).plot(ax=ax,linewidth=1,c='b',marker='x',
                         label='bias_median')  # ★

### temporal mean and std for whole period
df['mean']= df.mean(axis=1)
df['median']= df_med.mean(axis=1)  # ★
mean = [df['mean'].mean()]*len(df)
std = df['mean'].std()
med = [df['median'].mean()]*len(df)  # ★

### mode method
line1, = ax.plot(df.index, mean, 'tomato',label='temporal mean (mode method)')
fill1 = ax.fill_between(df.index, np.array(mean) - 0.2, np.array(mean) + 0.2, color='tomato', alpha=0.2,label='± 0.2 dB')  # ★

### median method
line2, = ax.plot(df.index, med, 'c',label='temporal mean (median method)')
fill2 = ax.fill_between(df.index, np.array(med) - 0.2, np.array(med) + 0.2, color='c', alpha=0.2,label='± 0.2 dB')  # ★

### examine bad data quality period
mask = df.index[abs(df['mean'] - mean) > 0.2]
mask_med = df.index[abs(df['median'] - med) > 0.2]
ax.scatter(mask, [ax.get_ylim()[0]]*len(mask),marker='x',linewidths=2,s=50,c='k')
ax.scatter(mask_med, [ax.get_ylim()[0]]*len(mask_med),marker='x',linewidths=2,s=50,c='b')

angles = [f'{ang:.1f}°' for ang in swp_angs[swp]]
if len(angles) >= 2:
    angles = angles[0] + ' ~ ' + angles[-1]
    
plt.title(f"$Z_{{DR}}$ Bias: {angles} {tdatetime.strftime('%Y/%m/%d UTC')}",
          fontsize=15)
plt.axhline(0, color='k', linestyle='-',linewidth=1.)
ax.set_xlabel('')
ax.axes.xaxis.set_ticklabels([])
ax.grid()

ax.legend(handles=[line1, line2], loc='upper right')

### show analysis period
# st1=pd.Timestamp(2021,9,12,4,00)
# et1=pd.Timestamp(2021,9,12,6,30)
# st2=pd.Timestamp(2021,9,12,6,30)
# et2=pd.Timestamp(2021,9,12,9,00)

# ax.axvspan(st1,et1,color='hotpink',zorder=0,alpha=0.1)
# ax.axvspan(st2,et2,color='mediumpurple',zorder=0,alpha=0.1)

# st=pd.Timestamp(2021,9,12,4,00)
# et=pd.Timestamp(2021,9,12,9,00)
# ax.axvspan(st,et,color='yellow',zorder=0,alpha=0.1)


# ax.set_xlim([pd.Timestamp(2021,9,12,0,00),pd.Timestamp(2021,9,12,15,00)])
ax.xaxis.set_major_formatter(DateFormatter('%H:00'))
ax.set_xlabel('Time (UTC)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0,ha='center')

plt.show()
fig.savefig(f'{outdir}Timeseries_Bias_Zh-Zdr.png',dpi=300,bbox_inches='tight')
# %%
