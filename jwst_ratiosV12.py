#changed one plot to Ne3/Ne2 vs Ar3/Ar2
import os, glob
from pylab import *
from scipy import stats
from scipy.interpolate import griddata
import scipy.constants as cst
from astropy.io import ascii, fits
from astropy.stats import mad_std
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from matplotlib.patches import Polygon, FancyArrowPatch
import roman as rm
import os
import pandas as pd

# Get the directory of the current script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Change the current working directory to the script's directory
os.chdir(script_dir)

fig_width_pt = 469.75499  # Get this from LaTeX using \showthe\columnwidth
inches_per_pt = 1.0/72.27          # Convert pt to inch
golden_mean = (sqrt(5)-1.0)/2.0      # Aesthetic ratio
fig_width = fig_width_pt*inches_per_pt  # width in inches
fig_height = fig_width * golden_mean    # height in inches
fig_size =  [fig_width,fig_height]
fig_size =  [8,6]
params = {'backend': 'pdf',
          'axes.labelsize': 14,
          'font.size': 12,
          'legend.fontsize': 12,
          'xtick.labelsize': 12,
          'ytick.labelsize': 12,
          'lines.dash_joinstyle' : 'round',
          'lines.dash_capstyle' : 'round',
          'lines.solid_joinstyle' : 'round',
          'lines.solid_capstyle' : 'round',
          'lines.dotted_pattern' : [1, 2],
          'lines.dashed_pattern' : [4, 3],
          'lines.dashdot_pattern' : [4, 3, 1, 4],
          'text.usetex': False,
          'mathtext.fontset' : 'stixsans',
          'mathtext.default' : 'rm',
          'xtick.direction' : 'in',
          'ytick.direction' : 'in',
          'xtick.top' : True,
          'ytick.right' : True,
          'figure.figsize': fig_size}
rcParams.update(params)
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Observed Line ratios
# Line ratios desired to build the diagrams, defined in ratios.in
fi = '/Users/nacharya/Downloads/Project/ratios_jwstV4.in'
rtab = ascii.read(fi,delimiter = '|',header_start = 1,data_start = 3)
rtab.remove_column(rtab.colnames[0])
rtab.remove_column(rtab.colnames[-1])

xlines = [(x.replace(' ','')).split('/') for x in rtab['xrat']]
ylines = [(y.replace(' ','')).split('/') for y in rtab['yrat']]
xlim = [array((str(x).replace(' ','')).split(',')).astype(float) for x in rtab['xlim']]
ylim = [array((str(y).replace(' ','')).split(',')).astype(float) for y in rtab['ylim']]
Uagn = [array((str(y).replace(' ','')).split(',')).astype(float) for y in rtab['Uagn']]
nagn = [array((str(y).replace(' ','')).split(',')).astype(float) for y in rtab['nagn']]
Ulin = [array((str(y).replace(' ','')).split(',')).astype(float) for y in rtab['Ulin']]
nlin = [array((str(y).replace(' ','')).split(',')).astype(float) for y in rtab['nlin']]
Ulopez = [array((str(y).replace(' ','')).split(',')).astype(float) for y in rtab['Ulopez']] # Added for lopez24
nlopez = [array((str(y).replace(' ','')).split(',')).astype(float) for y in rtab['nlopez']] # Added for lopez24
leg = list(rtab['legend'])

lines = set()
ll = [[lii.split('+') for lii in li] for li in xlines + ylines]

# Flatten irregular list
flatlist = lambda irregular_list:[element for item in irregular_list for element in flatlist(item)] if type(irregular_list) is list else [irregular_list]
ll = flatlist(ll)
[lines.add(li) for li in ll]
lines.discard('')
lines = list(lines)

#~~~~ Read Theoretical emission-line fluxes from CLOUDY simulations ~~~~#

#diragn = os.path.expanduser('~') + '/docs/jafo/cloudy/e02/Jin12_mid/'
diragn = '/Users/nacharya/Downloads/cloudy/e02/Jin12_mid/'
nameagn = 'Jin12_mid'

dirlin = '/Users/nacharya/Downloads/cloudy/e02/n4594+AD/'
namelin =  'n4594+AD'

dirlopez = '/Users/nacharya/Downloads/cloudy/e02/lopez24/' # Added for lopez24
namelopez = 'lopez24' # Added for lopez24

Zagn = '0.02'    # Choose metallicity for AGN models
Zlin = '0.02' # Choose metallicity for LINER models
Zlopez = '0.02' # Choose metallicity for lopez24 models

# Dictionaries to save the line ratios from the simulations as a function of logU and logn.
agndict, lindict, lopezdict = {'U': [],'n': []}, {'U': [],'n': []}, {'U': [], 'n': []} # Added lopezdict
agngrid, lingrid, lopezgrid = {}, {}, {} # Added lopezgrid
for li in lines:
    agndict[li], lindict[li], lopezdict[li] = [], [], [] # Added lopezdict[li]

ux, nx = concatenate(Uagn), concatenate(nagn)
ux, nx = ux[ux != 0], nx[nx != 0]
ux, nx = arange(min(ux),max(ux) + 0.5,0.5), arange(min(nx),max(nx) + 0.5,0.5)

if len(ux) > 0:

    for ui in arange(min(ux),max(ux) + 0.5,0.5):
        if ui == 0:
            continue

        tab = ascii.read(diragn + nameagn + '_' + str(ui) + '_z' + Zagn + '.output',delimiter = '|',header_start = 0,data_start = 2)

        i = [(li == tab['Line']).nonzero()[0][0] for li in lines]

        for ni in nx:
              agndict['U'].append(ui), agndict['n'].append(ni)
              [agndict[li].append(float(tab['n' + str(ni)][ii])) for ii,li in zip(i,lines)]

    agngrid['U'], agngrid['n'] = arange(min(ux),max(ux) + 0.01,0.01), arange(min(nx),max(nx) + 0.05,0.05)
    ugrid, ngrid = mgrid[min(ux):max(ux):len(agngrid['U'])*1j,min(nx):max(nx):len(agngrid['n'])*1j]

    for li in lines:
        agngrid[li] = griddata((agndict['U'],agndict['n']),array(agndict[li]),(ugrid,ngrid),method = 'cubic')

ux, nx = concatenate(Ulin), concatenate(nlin)
ux, nx = ux[ux != 0], nx[nx != 0]
ux, nx = arange(min(ux),max(ux) + 0.5,0.5), arange(min(nx),max(nx) + 0.5,0.5)

if len(ux) > 0:

    for ui in arange(min(ux),max(ux) + 0.5,0.5):
        if ui == 0:
            continue

        tab = ascii.read(dirlin + namelin + '_' + str(ui) + '_z' + Zlin + '.output',delimiter = '|',header_start = 0,data_start = 2)

        i = [(li == tab['Line']).nonzero()[0][0] for li in lines]

        for ni in nx:
              lindict['U'].append(ui), lindict['n'].append(ni)
              [lindict[li].append(float(tab['n' + str(ni)][ii])) for ii,li in zip(i,lines)]

    lingrid['U'] = arange(min(ux),max(ux) + 0.01,0.01)
    lingrid['n'] = arange(min(nx),max(nx) + 0.05,0.05)
    ugrid, ngrid = mgrid[min(ux):max(ux):len(lingrid['U'])*1j, min(nx):max(nx):len(lingrid['n'])*1j]

    for li in lines:
        lingrid[li] = griddata((lindict['U'],lindict['n']),array(lindict[li]),(ugrid,ngrid),method = 'cubic')

# --- Added for lopez24 model ---
ux, nx = concatenate(Ulopez), concatenate(nlopez)
ux, nx = ux[ux != 0], nx[nx != 0]
ux, nx = arange(min(ux),max(ux) + 0.5,0.5), arange(min(nx),max(nx) + 0.5,0.5)

if len(ux) > 0:

    for ui in arange(min(ux),max(ux) + 0.5,0.5):
        if ui == 0:
            continue

        tab = ascii.read(dirlopez + namelopez + '_' + str(ui) + '_z' + Zlopez + '.output',delimiter = '|',header_start = 0,data_start = 2)

        i = [(li == tab['Line']).nonzero()[0][0] for li in lines]

        for ni in nx:
              lopezdict['U'].append(ui), lopezdict['n'].append(ni)
              [lopezdict[li].append(float(tab['n' + str(ni)][ii])) for ii,li in zip(i,lines)]

    lopezgrid['U'], lopezgrid['n'] = arange(min(ux),max(ux) + 0.01,0.01), arange(min(nx),max(nx) + 0.05,0.05)
    ugrid, ngrid = mgrid[min(ux):max(ux):len(lopezgrid['U'])*1j, min(nx):max(nx):len(lopezgrid['n'])*1j]

    for li in lines:
        lopezgrid[li] = griddata((lopezdict['U'],lopezdict['n']),array(lopezdict[li]),(ugrid,ngrid),method = 'cubic')
# --- End added for lopez24 model ---


# ---------------------------------------------------------
# Shock photoionization models
# ---------------------------------------------------------

#~~~~ Read Shock Models ~~~~#
dirshock = './'  # Current directory - UPDATE THIS if needed
nameshock = 'Shock_models.dat'

# Line mapping between your notation and shock model columns
line_mapping = {
    'ar2_7.0': 'ar2_7.0',
    'ne6_7.7': 'ne6_7.7', 
    'ar3_9.0': 'ar3_9.0',
    'siv_10.5': 'SIV_10m',
    'ne2_12.8': 'ne2_12.8',
    'ne5_14.3': 'ne5_14.3',
    'ne3_15.6': 'ne3_15.6',
    'nev_24.3': 'NeV_24m',
    'o4_25.9': 'o4_25.9',
}

try:
    shocktab = ascii.read(
        dirshock + nameshock,
        format='basic',
        delimiter=' ',
        comment='#',
        guess=False
    )      
    shockdict = {'v_shock': [], 'n': []}
    shockgrid = {}
    
    for li in lines:
        shockdict[li] = []
    
    # Read shock model data
    for row in shocktab:
        logn = row['logn_H']
        vshock = row['v_shock']
        
        shockdict['v_shock'].append(vshock)
        shockdict['n'].append(logn)
        
        for li in lines:
            if li in line_mapping and line_mapping[li] in shocktab.colnames:
                value = row[line_mapping[li]]
                if value > 0:
                    shockdict[li].append(log10(value))  # Convert to log10
                else:
                    shockdict[li].append(nan)
            else:
                shockdict[li].append(nan)
    
    # Create interpolated grid
    vshock_vals = unique(array(shockdict['v_shock']))
    nshock_vals = unique(array(shockdict['n']))
    
    if len(vshock_vals) > 1 and len(nshock_vals) > 1:
        shockgrid['v_shock'] = arange(min(vshock_vals), max(vshock_vals) + 1, 1)
        shockgrid['n'] = arange(min(nshock_vals), max(nshock_vals) + 0.05, 0.05)
        vgrid, ngrid = mgrid[min(vshock_vals):max(vshock_vals):len(shockgrid['v_shock'])*1j,
                            min(nshock_vals):max(nshock_vals):len(shockgrid['n'])*1j]
        
        for li in lines:
            if not all(isnan(shockdict[li])):
                valid_idx = ~isnan(array(shockdict[li]))
                if sum(valid_idx) > 3:
                    shockgrid[li] = griddata(
                        (array(shockdict['v_shock'])[valid_idx], array(shockdict['n'])[valid_idx]),
                        array(shockdict[li])[valid_idx],
                        (vgrid, ngrid),
                        method='cubic'
                    )
        
        shock_models_loaded = True
        print("Shock models loaded successfully!")
        print(f"  v_shock range: {min(vshock_vals)} - {max(vshock_vals)} km/s")
        print(f"  logn_H range: {min(nshock_vals)} - {max(nshock_vals)}")
    else:
        shock_models_loaded = False
        print("Warning: Insufficient shock model data for interpolation")
        
except Exception as e:
    shock_models_loaded = False
    print(f"Warning: Could not load shock models: {e}")
    print("Continuing without shock models...")



#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Read the observed line fluxes from the tables with JWST measurements
fl = {'name':[]}
for li in lines:
    fl[li] = []
    fl['err_' + li.split('_')[-1]] = []

files = glob.glob('./*_lines.dat')
for fi in files:
    fl['name'].append(fi.split('_lines')[0][2:])
    tab = ascii.read(fi,delimiter = '|',header_start = 0,data_start = 2,exclude_names = ['col0','col19'])
    for li in lines:
        ii = tab['Line'] == li

        if (True in ii):
            F = float(tab['F'][ii][0])
            I = float(tab['I'][ii][0])
            eF = float(tab['eF'][ii][0])
            eI = float(tab['eI'][ii][0])

            # Decide whether to use I or F
            use_I = False
            
            # Special lines preference (original logic preserved but improved)
            if (li == 'o4_25.9') or (li == 'fe2_26.0'):
                 if I > 0:
                     use_I = True
            
            # General fallback if F is missing but I exists (fixes missing ReveaLLAGN points)
            if (F == 0) and (I > 0):
                use_I = True
            
            if use_I:
                fl[li].append(I)
                # Use eI if valid, otherwise fallback to eF (fixes cases where I is good but eI is 0)
                if eI > 0:
                    fl['err_' + li.split('_')[-1]].append(eI)
                else:
                    fl['err_' + li.split('_')[-1]].append(eF)
            else:
                fl[li].append(F)
                fl['err_' + li.split('_')[-1]].append(eF)

        else:
            fl[li].append(nan)
            fl['err_' + li.split('_')[-1]].append(nan)

fl['name'] = array(fl['name'])

xlims = [10**(-2), 15.]
ylims = [10**(-5), 50.]
# --- MODIFIED: Define the list of plots for the 2x2 grid with all parameters ---
grid_plot_definitions = [
    (
        ['ar3_9.0', 'ar2_7.0'],   # x_lines: ArIII/ArII
        ['ne5_14.3', 'ne2_12.8'],  # y_lines: NeV/NeII
        xlims, [10**(-5), 100], 'best',
        Uagn[1], nagn[1], Ulin[1], nlin[1], Ulopez[1], nlopez[1]
    ),
    (
        ['ar3_9.0', 'ar2_7.0'],   # x_lines: ArIII/ArII
        ['ne6_7.7', 'ne5_14.3'],   # y_lines: NeVI/NeV
        xlims, [10**(-2.5), 20.], 'best',
        Uagn[3], nagn[3], Ulin[3], nlin[3], Ulopez[3], nlopez[3]
    ),
    # (
    #     ['ne3_15.6', 'ne2_12.8'],  # x_lines: NeIII/NeII
    #     ['ne6_7.7', 'ne3_15.6'],   # y_lines: NeVI/NeII
    #     xlims, ylims, 'best',
    #     Uagn[2], nagn[2], Ulin[2], nlin[2], Ulopez[2], nlopez[2]
    # ),
    (
        ['ar3_9.0', 'ar2_7.0'],  # x_lines: NeIII/NeII
        ['ne6_7.7', 'ne3_15.6'],   # y_lines: NeVI/NeII
        xlims, [10**(-5), 50.], 'best',
        Uagn[2], nagn[2], Ulin[2], nlin[2], Ulopez[2], nlopez[2]
    ),    
    (
        ['ne3_15.6', 'ne2_12.8'],  # x_lines: NeIII/NeII
        ['o4_25.9', 'ne2_12.8'],   # y_lines: OIV/NeII
        xlims, ylims, 'best',  # x_lim, y_lim, legend_loc
        Uagn[0], nagn[0], Ulin[0], nlin[0], Ulopez[0], nlopez[0] # All model parameters
    )    
]

# Initialize figure for the 2x2 grid
fig_grid, axes_grid = plt.subplots(2, 2, figsize=(12, 10))
axes_grid = axes_grid.flatten() # Flatten the 2x2 array of axes for easier iteration
plot_counter = 0 # Counter for the subplot index

for idx, (xli,yli,xlimi,ylimi,legi,uagni,nagni,ulini,nlini,ulopezi,nlopezi) in enumerate(grid_plot_definitions):
    #filter out U=-1.5 from the modls
    uagni = uagni[uagni !=-1.5]
    ulopezi = ulopezi[ulopezi !=-1.5]
    
    # Each step correspond to a line in ratios.in, e.g. a combination of line ratios
    xnumlab, xdenlab, ynumlab, ydenlab = xli[0].split('+'), xli[1].split('+'), yli[0].split('+'), yli[1].split('+')

    exnumlab = ['err_' + x.split('_')[-1] for x in xnumlab]
    exdenlab = ['err_' + x.split('_')[-1] for x in xdenlab]
    eynumlab = ['err_' + y.split('_')[-1] for y in ynumlab]
    eydenlab = ['err_' + y.split('_')[-1] for y in ydenlab]

    xnum = [array(fl[x]) for x in xnumlab]
    exnum = [array(fl[x]) for x in exnumlab]
    xden = [array(fl[x]) for x in xdenlab]
    exden = [array(fl[x]) for x in exdenlab]
    ynum = [array(fl[y]) for y in ynumlab]
    eynum = [array(fl[y]) for y in eynumlab]
    yden = [array(fl[y]) for y in ydenlab]
    eyden = [array(fl[y]) for y in ydenlab]

    # Discard elements without valid measurements (0.), flag upper and lower limits
    ii, ux, lx, uy, ly = True, False, False, False, False

    for x in xnum:
        ii = ii & (x > 0.)
        ux = ux | (x < 0.)
        lx = lx | (x > 0.)
        uy = uy | (x > 0.)
        ly = ly | (x > 0.)
    for x in xden:
        ii = ii & (x > 0.)
        ux = ux & (x > 0.)
        lx = lx & (x < 0.)
        uy = uy & (x > 0.)
        ly = ly & (x > 0.)
    for y in ynum:
        ii = ii & (y > 0.)
        ux = ux & (y > 0.)
        lx = lx & (y > 0.)
        uy = uy & (y < 0.)
        ly = ly & (y > 0.)
    for y in yden:
        ii = ii & (y > 0.)
        ux = ux & (y > 0.)
        lx = lx & (y > 0.)
        uy = uy & (y > 0.)
        ly = ly & (y < 0.)

    ii = (ii).nonzero()[0]
    ux = (ux).nonzero()[0]
    lx = (lx).nonzero()[0]
    uy = (uy).nonzero()[0]
    ly = (ly).nonzero()[0]

    # Sum the lines if more than one is in the numerator or the denominator lists and propagate the errors
    xnum = sum(abs(array(xnum)),axis = 0)
    exnum = sqrt(sum(array(exnum)**2,axis = 0))
    xden = sum(abs(array(xden)),axis = 0)
    exden = sqrt(sum(array(exden)**2,axis = 0))
    ynum = sum(abs(array(ynum)),axis = 0)
    eynum = sqrt(sum(array(eynum)**2,axis = 0))
    yden = sum(abs(array(yden)),axis = 0)
    eyden = sqrt(sum(array(eyden)**2,axis = 0))

    # Calculate line ratios and corresponding errors:
    xi, yi, exi, eyi = zeros(len(xnum)), zeros(len(ynum)), zeros(len(xnum)), zeros(len(ynum))

    xi[ii] = xnum[ii]/xden[ii]
    xi[ux] = -xnum[ux]/xden[ux]
    xi[lx] = xnum[lx]/xden[lx]
    xi[uy] = xnum[uy]/xden[uy]
    xi[ly] = xnum[ly]/yden[ly]
    yi[ii] = ynum[ii]/yden[ii]
    yi[uy] = -ynum[uy]/yden[uy]
    yi[ly] = ynum[ly]/yden[ly]
    yi[ux] = ynum[ux]/xden[ux]
    yi[lx] = ynum[lx]/yden[lx]

    exi[ii] = abs(xi[ii]) * sqrt((exnum[ii]/xnum[ii])**2 + (exden[ii]/xden[ii])**2)
    exi[uy] = abs(xi[uy]) * sqrt((exnum[uy]/xnum[uy])**2 + (exden[uy]/xden[uy])**2)
    exi[ly] = abs(xi[ly]) * sqrt((exnum[ly]/xnum[ly])**2 + (exden[ly]/xden[ly])**2)

    eyi[ii] = abs(yi[ii]) * sqrt((eynum[ii]/ynum[ii])**2 + (eyden[ii]/yden[ii])**2)
    eyi[ux] = abs(yi[ux]) * sqrt((eynum[ux]/ynum[ux])**2 + (eyden[ux]/yden[ux])**2)
    eyi[lx] = abs(yi[lx]) * sqrt((eynum[lx]/ynum[lx])**2 + (eyden[lx]/yden[lx])**2)

    # Threshold for the errors to avoid 0.00 due to the truncation (rounding)
    exi[ii] = clip(exi[ii],0.01,None)
    exi[uy] = clip(exi[uy],0.01,None)
    exi[ly] = clip(exi[ly],0.01,None)

    eyi[ii] = clip(eyi[ii],0.01,None)
    eyi[ux] = clip(eyi[ux],0.01,None)
    eyi[lx] = clip(eyi[lx],0.01,None)

    # Use the next subplot in the grid
    ax = axes_grid[plot_counter]
    plot_counter += 1
    # Clear the current subplot to ensure it's fresh for the new plot
    ax.cla()

    file = '+'.join(ynumlab) + '_' + '+'.join(ydenlab) + '_vs_' + '+'.join(xnumlab) + '_' + '+'.join(xdenlab)
    f = open('./figs/' + file.replace('.','p') + '.dat','w')
    print('%-15s' % '#Name','%-7s' % 'Type',''.join(['%7s' % '+'.join(xnumlab),'/','%-7s' % '+'.join(xdenlab)]),''.join(['%7s' % '+'.join(ynumlab),'/','%-7s' % '+'.join(ydenlab)]),file = f)
    print('%-15s' % '#','%-7s' % ' ',''.join(['%7s' % 'ratio',' ','%-7s' % 'err']),''.join(['%7s' % 'ratio',' ','%-7s' % 'err']),file = f)

    ij = list(set(ii))
    uxj = list(set(ux))
    lxj = list(set(lx))
    uyj = list(set(uy))
    lyj = list(set(ly))

    msi, msi1, msi2, msi3 = 6.5,6.5,7.,6.5
    symi, symi1, symi2, symi3 = 's', 'D', 'o', 's'
    coli, coli1, coli2, coli3 = '0.5', 'Gray', 'DarkOrange', 'BlueViolet'
    labi, labi1, labi2, labi3 = '', 'Spitzer/IRS', 'LLAGN', 'Seyferts'

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # Plot line ratios
    if len(ij) > 0:
        # Get names of currently valid detections
        names_ij = fl['name'][ij]
        
        # 1. Define the Spitzer/IRS subsets

        # Subset : Files with 'irs' (IRS)
        iirs = [('irs' in fi) for fi in names_ij]
        
        # 2. Other existing categories
        irev = [('reveal' in fi) | ('llagn' in fi) for fi in names_ij]
        imiri = ['miri' in fi for fi in names_ij]
        
        # Convert these boolean filters into index lists
        ij1 = list(array(ij)[iirs])
        ij2 = list(array(ij)[irev])
        ij3 = list(array(ij)[imiri])

        # Helper to calculate the log-space error bars for plotting
        def get_plotting_errs(inds):
            xe = [xi[inds] - 10**(log10(xi[inds]) - exi[inds]/xi[inds] * 1./log(10.)), -xi[inds] + 10**(log10(xi[inds]) + exi[inds]/xi[inds] * 1./log(10.))]
            ye = [yi[inds] - 10**(log10(yi[inds]) - eyi[inds]/yi[inds] * 1./log(10.)), -yi[inds] + 10**(log10(yi[inds]) + eyi[inds]/yi[inds] * 1./log(10.))]
            return xe, ye

        # --- PLOT DETECTIONS ---

        # IRS Seyfert: Gray Diamonds
        #if ij_sey:
        #    xe, ye = get_plotting_errs(ij_sey)
        #    ax.errorbar(xi[ij_sey], yi[ij_sey], xerr=xe, yerr=ye, fmt='D', mec='Purple', ms=msi1, color='Gray', label='IRS Seyfert', ecolor='Purple', elinewidth=0.7, alpha=0.7, zorder=4)

        # IRS LINER: Gray Diamonds
        #if ij_lin:
        #    xe, ye = get_plotting_errs(ij_lin)
        #    ax.errorbar(xi[ij_lin], yi[ij_lin], xerr=xe, yerr=ye, fmt='D', mec='Orange', ms=msi1, color='Gray', label='IRS LINER', ecolor='Orange', elinewidth=0.7, alpha=0.7, zorder=4)

        # Spitzer/IRS : Gray Diamonds
        if ij1:
            xe, ye = get_plotting_errs(ij1)
            ax.errorbar(xi[ij1], yi[ij1], xerr=xe, yerr=ye, fmt=symi1, mec='none', ms=msi1, color=coli1, label=labi1, ecolor=coli1, elinewidth=0.7, alpha=0.3, zorder=1)
            
        # ReveaLLAGN
        if ij2:
            xe, ye = get_plotting_errs(ij2)
            ax.errorbar(xi[ij2], yi[ij2], xerr=xe, yerr=ye, fmt=symi2, mec='none', ms=msi2, color=coli2, label=labi2, ecolor=coli2, elinewidth=0.7, alpha=0.5, zorder=2)
            
        # MIRI (JWST)
        if ij3:
            xe, ye = get_plotting_errs(ij3)
            ax.errorbar(xi[ij3], yi[ij3], xerr=xe, yerr=ye, fmt=symi3, mec='none', ms=msi3, color=coli3, label=labi3, ecolor=coli3, elinewidth=0.7, alpha=0.8, zorder=5)

        # Print all detections to dat file
        for obii,xii,exii,yii,eyii in zip(fl['name'][ij],xi[ij],exi[ij],yi[ij],eyi[ij]):
            print(' '.join(['%-15s' % obii,'%7s' % str('%4.2f' % xii),'%-7s' % str('%4.2f' % exii),'%7s' % str('%4.2f' % yii),'%-7s' % str('%4.2f' % eyii)]),file = f)

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # Plot upper limits
    if len(uxj) > 0:
        iirs = ['irs' in fi for fi in fl['name'][uxj]]
        irev = [('reveal' in fi) | ('llagn' in fi) for fi in fl['name'][uxj]]
        imiri = ['miri' in fi for fi in fl['name'][uxj]]
        uxj1, uxj2, uxj3 = list(array(uxj)[iirs]), list(array(uxj)[irev]), list(array(uxj)[imiri])
        # ax.errorbar(abs(xi[uxj1]),yi[uxj1],yerr = [yi[uxj1] - 10**(log10(yi[uxj1]) - eyi[uxj1]/yi[uxj1] * 1./log(10.)),-yi[uxj1] + 10**(log10(yi[uxj1]) + eyi[uxj1]/yi[uxj1] * 1./log(10.))],fmt = symi1,ms = msi1,ls = 'none',capsize = 0,mfc = 'none',mec = coli1,color = 'none',mew = 0.7,elinewidth = 0.7,alpha = 0.5,zorder = 5)
        # ax.errorbar(abs(xi[uxj2]),yi[uxj2],yerr = [yi[uxj2] - 10**(log10(yi[uxj2]) - eyi[uxj2]/yi[uxj2] * 1./log(10.)),-yi[uxj2] + 10**(log10(yi[uxj2]) + eyi[uxj2]/yi[uxj2] * 1./log(10.))],fmt = symi2,ms = msi2,ls = 'none',capsize = 0,mfc = 'none',mec = coli2,color = 'none',mew = 0.7,elinewidth = 0.7,alpha = 0.5,zorder = 5)
        # ax.errorbar(abs(xi[uxj3]),yi[uxj3],yerr = [yi[uxj3] - 10**(log10(yi[uxj3]) - eyi[uxj3]/yi[uxj3] * 1./log(10.)),-yi[uxj3] + 10**(log10(yi[uxj3]) + eyi[uxj3]/yi[uxj3] * 1./log(10.))],fmt = symi3,ms = msi3,ls = 'none',capsize = 0,mfc = 'none',mec = coli3,color = 'none',mew = 0.7,elinewidth = 0.7,alpha = 0.5,zorder = 5)
        #[ax.add_patch(FancyArrowPatch((xii,yii),(xii / (xlimi[1]/xlimi[0])**0.065,yii),arrowstyle = '->',ec = coli1,mutation_scale = 10,lw = 0.7,zorder = 5,shrinkA=3.5,alpha = 0.5)) for xii,yii in zip(abs(xi[uxj1]),yi[uxj1])]
        #[ax.add_patch(FancyArrowPatch((xii,yii),(xii / (xlimi[1]/xlimi[0])**0.065,yii),arrowstyle = '->',ec = coli2,mutation_scale = 10,lw = 0.7,zorder = 5,shrinkA=3.5,alpha = 0.5)) for xii,yii in zip(abs(xi[uxj2]),yi[uxj2])]
        #[ax.add_patch(FancyArrowPatch((xii,yii),(xii / (xlimi[1]/xlimi[0])**0.065,yii),arrowstyle = '->',ec = coli3,mutation_scale = 10,lw = 0.7,zorder = 5,shrinkA=3.5,alpha = 0.5)) for xii,yii in zip(abs(xi[uxj3]),yi[uxj3])]
        for obii,xii,exii,yii,eyii in zip(fl['name'][uxj],abs(xi[uxj]),exi[uxj],yi[uxj],eyi[uxj]):
            print(' '.join(['%-15s' % obii,'%7s' % str('< %4.2f' % xii),'%-7s' % str('%4.2f' % exii),'%7s' % str('%4.2f' % yii),'%-7s' % str('%4.2f' % eyii)]),file = f)

    if len(lxj) > 0:
        iirs = ['irs' in fi for fi in fl['name'][lxj]]
        irev = [('reveal' in fi) | ('llagn' in fi) for fi in fl['name'][lxj]]
        imiri = ['miri' in fi for fi in fl['name'][lxj]]
        lxj1, lxj2, lxj3 = list(array(lxj)[iirs]), list(array(lxj)[irev]), list(array(lxj)[imiri])
        # ax.errorbar(abs(xi[lxj1]),yi[lxj1],yerr = [yi[lxj1] - 10**(log10(yi[lxj1]) - eyi[lxj1]/yi[lxj1] * 1./log(10.)),-yi[lxj1] + 10**(log10(yi[lxj1]) + eyi[lxj1]/yi[lxj1] * 1./log(10.))],fmt = symi1,ms = msi1,ls = 'none',capsize = 0,mfc = 'none',mec = coli1,color = 'none',mew = 0.7,elinewidth = 0.7,alpha = 0.5,zorder = 5)
        # ax.errorbar(abs(xi[lxj2]),yi[lxj2],yerr = [yi[lxj2] - 10**(log10(yi[lxj2]) - eyi[lxj2]/yi[lxj2] * 1./log(10.)),-yi[lxj2] + 10**(log10(yi[lxj2]) + eyi[lxj2]/yi[lxj2] * 1./log(10.))],fmt = symi2,ms = msi2,ls = 'none',capsize = 0,mfc = 'none',mec = coli2,color = 'none',mew = 0.7,elinewidth = 0.7,alpha = 0.5,zorder = 5)
        # ax.errorbar(abs(xi[lxj3]),yi[lxj3],yerr = [yi[lxj3] - 10**(log10(yi[lxj3]) - eyi[lxj3]/yi[lxj3] * 1./log(10.)),-yi[lxj3] + 10**(log10(yi[lxj3]) + eyi[lxj3]/yi[lxj3] * 1./log(10.))],fmt = symi3,ms = msi3,ls = 'none',capsize = 0,mfc = 'none',mec = coli3,color = 'none',mew = 0.7,elinewidth = 0.7,alpha = 0.5,zorder = 5)
        #[ax.add_patch(FancyArrowPatch((xii,yii),(xii * (xlimi[1]/xlimi[0])**0.065,yii),arrowstyle = '->',ec = coli1,mutation_scale = 10,lw = 0.7,zorder = 5,shrinkA=3.5,alpha = 0.5)) for xii,yii in zip(abs(xi[lxj1]),yi[lxj1])]
        #[ax.add_patch(FancyArrowPatch((xii,yii),(xii * (xlimi[1]/xlimi[0])**0.065,yii),arrowstyle = '->',ec = coli2,mutation_scale = 10,lw = 0.7,zorder = 5,shrinkA=3.5,alpha = 0.5)) for xii,yii in zip(abs(xi[lxj2]),yi[lxj2])]
        #[ax.add_patch(FancyArrowPatch((xii,yii),(xii * (xlimi[1]/xlimi[0])**0.065,yii),arrowstyle = '->',ec = coli3,mutation_scale = 10,lw = 0.7,zorder = 5,shrinkA=3.5,alpha = 0.5)) for xii,yii in zip(abs(xi[lxj3]),yi[lxj3])]
        for obii,xii,exii,yii,eyii in zip(fl['name'][lxj],xi[lxj],exi[lxj],yi[lxj],eyi[lxj]):
            print(' '.join(['%-15s' % obii,'%7s' % str('> %4.2f' % xii),'%-7s' % str('%4.2f' % exii),'%7s' % str('%4.2f' % yii),'%-7s' % str('%4.2f' % eyii)]),file = f)

    if len(uyj) > 0:
        iirs = ['irs' in fi for fi in fl['name'][uyj]]
        irev = [('reveal' in fi) | ('llagn' in fi) for fi in fl['name'][uyj]]
        imiri = ['miri' in fi for fi in fl['name'][uyj]]
        uyj1, uyj2, uyj3 = list(array(uyj)[iirs]), list(array(uyj)[irev]), list(array(uyj)[imiri])
        # ax.errorbar(xi[uyj1],abs(yi[uyj1]),xerr = [xi[uyj1] - 10**(log10(xi[uyj1]) - exi[uyj1]/xi[uyj1] * 1./log(10.)),-xi[uyj1] + 10**(log10(xi[uyj1]) + exi[uyj1]/xi[uyj1] * 1./log(10.))],fmt = symi1,ms = msi1,ls = 'none',capsize = 0,mfc = 'none',mec = coli1,color = 'none',mew = 0.7,elinewidth = 0.7,alpha = 0.5,zorder = 5)
        # ax.errorbar(xi[uyj2],abs(yi[uyj2]),xerr = [xi[uyj2] - 10**(log10(xi[uyj2]) - exi[uyj2]/xi[uyj2] * 1./log(10.)),-xi[uyj2] + 10**(log10(xi[uyj2]) + exi[uyj2]/xi[uyj2] * 1./log(10.))],fmt = symi2,ms = msi2,ls = 'none',capsize = 0,mfc = 'none',mec = coli2,color = 'none',mew = 0.7,elinewidth = 0.7,alpha = 0.5,zorder = 5)
        # ax.errorbar(xi[uyj3],abs(yi[uyj3]),xerr = [xi[uyj3] - 10**(log10(xi[uyj3]) - exi[uyj3]/xi[uyj3] * 1./log(10.)),-xi[uyj3] + 10**(log10(xi[uyj3]) + exi[uyj3]/xi[uyj3] * 1./log(10.))],fmt = symi3,ms = msi3,ls = 'none',capsize = 0,mfc = 'none',mec = coli3,color = 'none',mew = 0.7,elinewidth = 0.7,alpha = 0.5,zorder = 5)
        #[ax.add_patch(FancyArrowPatch((xii,yii),(xii,yii / (ylimi[1]/ylimi[0])**0.065),arrowstyle = '->',ec = coli1,mutation_scale = 10,lw = 0.7,zorder = 5,shrinkA=3.5,alpha = 0.5)) for xii,yii in zip(xi[uyj1],abs(yi[uyj1]))]
        #[ax.add_patch(FancyArrowPatch((xii,yii),(xii,yii / (ylimi[1]/ylimi[0])**0.065),arrowstyle = '->',ec = coli2,mutation_scale = 10,lw = 0.7,zorder = 5,shrinkA=3.5,alpha = 0.5)) for xii,yii in zip(xi[uyj2],abs(yi[uyj2]))]
        #[ax.add_patch(FancyArrowPatch((xii,yii),(xii,yii / (ylimi[1]/ylimi[0])**0.065),arrowstyle = '->',ec = coli3,mutation_scale = 10,lw = 0.7,zorder = 5,shrinkA=3.5,alpha = 0.5)) for xii,yii in zip(xi[uyj3],abs(yi[uyj3]))]
        for obii,xii,exii,yii,eyii in zip(fl['name'][uyj],xi[uyj],exi[uyj],abs(yi[uyj]),eyi[uyj]):
            print(' '.join(['%-15s' % obii,'%7s' % str('%4.2f' % xii),'%-7s' % str('%4.2f' % exii),'%7s' % str('< %4.2f' % yii),'%-7s' % str('%4.2f' % eyii)]),file = f)

    if len(lyj) > 0:
        iirs = ['irs' in fi for fi in fl['name'][lyj]]
        irev = [('reveal' in fi) | ('llagn' in fi) for fi in fl['name'][lyj]]
        imiri = ['miri' in fi for fi in fl['name'][lyj]]
        lyj1, lyj2, lyj3 = list(array(lyj)[iirs]), list(array(lyj)[irev]), list(array(lyj)[imiri])
        # ax.errorbar(xi[lyj1],abs(yi[lyj1]),xerr = [xi[lyj1] - 10**(log10(xi[lyj1]) - exi[lyj1]/xi[lyj1] * 1./log(10.)),-xi[lyj1] + 10**(log10(xi[lyj1]) + exi[lyj1]/xi[lyj1] * 1./log(10.))],fmt = symi1,ms = msi1,ls = 'none',capsize = 0,mfc = 'none',mec = coli1,color = 'none',mew = 0.7,elinewidth = 0.7,alpha = 0.5,zorder = 5)
        # ax.errorbar(xi[lyj2],abs(yi[lyj2]),xerr = [xi[lyj2] - 10**(log10(xi[lyj2]) - exi[lyj2]/xi[lyj2] * 1./log(10.)),-xi[lyj2] + 10**(log10(xi[lyj2]) + exi[lyj2]/xi[lyj2] * 1./log(10.))],fmt = symi2,ms = msi2,ls = 'none',capsize = 0,mfc = 'none',mec = coli2,color = 'none',mew = 0.7,elinewidth = 0.7,alpha = 0.5,zorder = 5)
        # ax.errorbar(xi[lyj3],abs(yi[lyj3]),xerr = [xi[lyj3] - 10**(log10(xi[lyj3]) - exi[lyj3]/xi[lyj3] * 1./log(10.)),-xi[lyj3] + 10**(log10(yi[lyj3]) + eyi[lyj3]/yi[lyj3] * 1./log(10.))],fmt = symi3,ms = msi3,ls = 'none',capsize = 0,mfc = 'none',mec = coli3,color = 'none',mew = 0.7,elinewidth = 0.7,alpha = 0.5,zorder = 5)
        #[ax.add_patch(FancyArrowPatch((xii,yii),(xii * (xlimi[1]/xlimi[0])**0.065,yii),arrowstyle = '->',ec = coli1,mutation_scale = 10,lw = 0.7,zorder = 5,shrinkA=3.5,alpha = 0.5)) for xii,yii in zip(xi[lyj1],abs(yi[lyj1]))]
        #[ax.add_patch(FancyArrowPatch((xii,yii),(xii * (xlimi[1]/xlimi[0])**0.065,yii),arrowstyle = '->',ec = coli2,mutation_scale = 10,lw = 0.7,zorder = 5,shrinkA=3.5,alpha = 0.5)) for xii,yii in zip(xi[lyj2],abs(yi[lyj2]))]
        #[ax.add_patch(FancyArrowPatch((xii,yii),(xii * (xlimi[1]/xlimi[0])**0.065,yii),arrowstyle = '->',ec = coli3,mutation_scale = 10,lw = 0.7,zorder = 5,shrinkA=3.5,alpha = 0.5)) for xii,yii in zip(xi[lyj3],abs(yi[lyj3]))]
        for obii,xii,exii,yii,eyii in zip(fl['name'][lyj],xi[lyj],exi[lyj],yi[lyj],eyi[lyj]):
            print(' '.join(['%-15s' % obii,'%7s' % str('> %4.2f' % xii),'%-7s' % str('%4.2f' % exii),'%7s' % str('> %4.2f' % yii),'%-7s' % str('%4.2f' % eyii)]),file = f)

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # Print average, median values and their associated dispersions

    sx = ij + uyj + lyj
    sy = ij + uxj + lxj

    print('# ' + '\t \t \t N | mean +/- std | median +/- mad',file = f)
    print('# ' + ''.join(['%7s' % '+'.join(xnumlab),'/','%-7s' % '+'.join(xdenlab)]) + ': \t' + str(len(xi[sx])) + ' | ' + '%-4.2f' % mean(xi[sx]) + ' ' + '%4.2f' % std(xi[sx]) + ' | ' + '%-4.2f' % median(xi[sx]) + ' ' + '%4.2f' % mad_std(xi[sx]),file = f)
    print('# ' + ''.join(['%7s' % '+'.join(ynumlab),'/','%-7s' % '+'.join(ydenlab)]) + ': \t' + str(len(yi[sy])) + ' | ' + '%-4.2f' % mean(yi[sy]) + ' ' + '%4.2f' % std(yi[sy]) + ' | ' + '%4.2f' % median(yi[sy]) + ' ' + '%4.2f' % mad_std(yi[sy]),file = f)
    print('#',file = f)

    f.close()

    ax.set_xscale('log')
    ax.set_yscale('log')

    # Plot model predictions for AGN
    xgrid = log10(sum([10.**agngrid[x] for x in xnumlab],axis = 0)) - log10(sum([10.**agngrid[x] for x in xdenlab],axis = 0))
    ygrid = log10(sum([10.**agngrid[y] for y in ynumlab],axis = 0)) - log10(sum([10.**agngrid[y] for y in ydenlab],axis = 0))
    iu = [(abs(ii - agngrid['U']) < 1.e-3).nonzero()[0][0] for ii in uagni]
    jn = [(abs(jj - agngrid['n']) < 1.e-3).nonzero()[0][0] for jj in nagni]

    [ax.plot(10**xgrid[ii,:],10**ygrid[ii,:],color = 'DodgerBlue',zorder = 0,alpha = 0.4,label = 'Disc (Jin+12 Mid)') for ii in [iu[0]]]
    [ax.plot(10**xgrid[ii,:],10**ygrid[ii,:],color = 'DodgerBlue',zorder = 0,alpha = 0.4) for ii in iu[1:]]
    [ax.plot(10**xgrid[:,jj],10**ygrid[:,jj],ls = ':',color = 'DodgerBlue',zorder = 0,alpha = 0.4) for jj in jn]

    # Proportionality to plot labels of density and ionisation for the model grids.
    dx = 0.04 * (log10(xlimi[1]) - log10(xlimi[0]))
    dy = 0.04 * (log10(ylimi[1]) - log10(ylimi[0]))

    label_done = False
    for ii,ui in zip(iu,uagni):
        xci, yci = [xgrid[ii,jj] for jj in jn], [ygrid[ii,jj] for jj in jn]

        pa = arctan2(yci[0] - yci[1], xci[0] - xci[1])
        xa, ya = 10.**(xci[0] + dx * cos(pa)), 10.**(yci[0] + dy * sin(pa))
        if (abs(pa) > pi/2.):
            pa -= pi

        pb = arctan2(yci[-1] - yci[-2],xci[-1] - xci[-2])
        xb, yb = 10.**(xci[-1] + dx * cos(pb)), 10.**(yci[-1] + dy * sin(pb))
        if (abs(pb) > pi/2.):
            pb -= pi

        if (xa > xlimi[0] * 1.01) & (xa < xlimi[1]/1.01) & (ya > ylimi[0] * 1.01) & (ya < ylimi[1]/1.01) & ((ya <= yb) or not ((xb > xlimi[0] * 1.01) & (xb < xlimi[1]/1.01) & (yb > ylimi[0] * 1.01) & (yb < ylimi[1]/1.01))):
            ax.text(xa,ya,'$U = $' + str(ui),va = 'center',ha = 'center',color = 'DodgerBlue',size = 6,zorder = 1,rotation = pa * 180./pi,bbox = dict(boxstyle = 'round,pad=0.1,rounding_size=0.1',fc = 'w',ec = 'None',alpha = 0.5))
            label_done = True
        elif (xb > xlimi[0] * 1.01) & (xb < xlimi[1]/1.01) & (yb > ylimi[0] * 1.01) & (yb < ylimi[1]/1.01):
            ax.text(xb,yb,'$U = $' + str(ui),va = 'center',ha = 'center',color = 'DodgerBlue',size = 6,zorder = 1,rotation = pb * 180./pi,bbox = dict(boxstyle = 'round,pad=0.1,rounding_size=0.1',fc = 'w',ec = 'None',alpha = 0.5))
            label_done = True
        if label_done: break

    label_done = False
    for jj,nj in zip(jn,nagni):
        xci, yci = [xgrid[ii,jj] for ii in iu], [ygrid[ii,jj] for ii in iu]

        pa = arctan2(yci[0] - yci[1],xci[0] - xci[1])
        xa, ya = 10.**(xci[0] + dx * cos(pa)), 10.**(yci[0] + dy * sin(pa))
        if (abs(pa) > pi/2.):
            pa -= pi
        pb = arctan2(yci[-1] - yci[-2],xci[-1] - xci[-2])
        xb, yb = 10.**(xci[-1] + dx * cos(pb)), 10.**(yci[-1] + dy * sin(pb))
        if (abs(pb) > pi/2.):
            pb -= pi
        if (xa > xlimi[0] * 1.01) & (xa < xlimi[1]/1.01) & (ya > ylimi[0] * 1.01) & (ya < ylimi[1]/1.01) & ((ya <= yb) or not ((xb > xlimi[0] * 1.01) & (xb < xlimi[1]/1.01) & (yb > ylimi[0] * 1.01) & (yb < ylimi[1]/1.01))):
            ax.text(xa,ya,'$n = $' + str(nj),va = 'center',ha = 'center',color = 'DodgerBlue',size = 6,zorder = 1,rotation = pa * 180./pi,bbox = dict(boxstyle = 'round,pad=0.1,rounding_size=0.1',fc = 'w',ec = 'None',alpha = 0.5))
            label_done = True
        elif (xb > xlimi[0] * 1.01) & (xb < xlimi[1]/1.01) & (yb > ylimi[0] * 1.01) & (yb < ylimi[1]/1.01):
            ax.text(xb,yb,'$n = $' + str(nj),va = 'center',ha = 'center',color = 'DodgerBlue',size = 6,zorder = 1,rotation = pb * 180./pi,bbox = dict(boxstyle = 'round,pad=0.1,rounding_size=0.1',fc = 'w',ec = 'None',alpha = 0.5))
            label_done = True
        if label_done: break

    # --- Added for lopez24 model plotting ---
    xgrid = log10(sum([10.**lopezgrid[x] for x in xnumlab],axis = 0)) - log10(sum([10.**lopezgrid[x] for x in xdenlab],axis = 0))
    ygrid = log10(sum([10.**lopezgrid[y] for y in ynumlab],axis = 0)) - log10(sum([10.**lopezgrid[y] for y in ydenlab],axis = 0))
    iu = [(abs(ii - lopezgrid['U']) < 1.e-3).nonzero()[0][0] for ii in ulopezi]
    jn = [(abs(jj - lopezgrid['n']) < 1.e-3).nonzero()[0][0] for jj in nlopezi]

    [ax.plot(10**xgrid[ii,:],10**ygrid[ii,:],color = 'Magenta',zorder = 0,alpha = 0.4,label = 'LLAGN (Lopez+24)') for ii in [iu[0]]]
    [ax.plot(10**xgrid[ii,:],10**ygrid[ii,:],color = 'Magenta',zorder = 0,alpha = 0.4) for ii in iu[1:]]
    [ax.plot(10**xgrid[:,jj],10**ygrid[:,jj],ls = ':',color = 'Magenta',zorder = 0,alpha = 0.4) for jj in jn]

    # Proportionality to plot labels of density and ionisation for the model grids.
    dx = 0.04 * (log10(xlimi[1]) - log10(xlimi[0]))
    dy = 0.04 * (log10(ylimi[1]) - log10(ylimi[0]))

    threshold_high = 1.05
    threshold_low = 1.05
    
    label_done = False
    for ii,ui in zip(iu,ulopezi):
        xci, yci = [xgrid[ii,jj] for jj in jn], [ygrid[ii,jj] for jj in jn]

        pa = arctan2(yci[0] - yci[1], xci[0] - xci[1])
        xa, ya = 10.**(xci[0] + dx * cos(pa)), 10.**(yci[0] + dy * sin(pa))
        if (abs(pa) > pi/2.):
            pa -= pi

        pb = arctan2(yci[-1] - yci[-2],xci[-1] - xci[-2])
        xb, yb = 10.**(xci[-1] + dx * cos(pb)), 10.**(yci[-1] + dy * sin(pb))
        if (abs(pb) > pi/2.):
            pb -= pi

        if (xa > xlimi[0] * 1.01) & (xa < xlimi[1]/1.01) & (ya > ylimi[0] * 1.01) & (ya < ylimi[1]/1.01) & ((ya <= yb) or not ((xb > xlimi[0] * 1.01) & (xb < xlimi[1]/1.01) & (yb > ylimi[0] * 1.01) & (yb < ylimi[1]/1.01))):
            ax.text(xa,ya,'$U = $' + str(ui),va = 'center',ha = 'center',color = 'Magenta',size = 6,zorder = 1,rotation = pa * 180./pi,bbox = dict(boxstyle = 'round,pad=0.1,rounding_size=0.1',fc = 'w',ec = 'None',alpha = 0.5))
            label_done = True
        elif (xb > xlimi[0] * 1.01) & (xb < xlimi[1]/1.01) & (yb > ylimi[0] * 1.01) & (yb < ylimi[1]/1.01):
            ax.text(xb,yb,'$U = $' + str(ui),va = 'center',ha = 'center',color = 'Magenta',size = 6,zorder = 1,rotation = pb * 180./pi,bbox = dict(boxstyle = 'round,pad=0.1,rounding_size=0.1',fc = 'w',ec = 'None',alpha = 0.5))
            label_done = True
        if label_done: break

    label_done = False
    for jj,nj in zip(jn,nlopezi):
        xci, yci = [xgrid[ii,jj] for ii in iu], [ygrid[ii,jj] for ii in iu]

        pa = arctan2(yci[0] - yci[1],xci[0] - xci[1])
        xa, ya = 10.**(xci[0] + dx * cos(pa)), 10.**(yci[0] + dy * sin(pa))
        if (abs(pa) > pi/2.):
            pa -= pi
        pb = arctan2(yci[-1] - yci[-2],xci[-1] - xci[-2])
        xb, yb = 10.**(xci[-1] + dx * cos(pb)), 10.**(yci[-1] + dy * sin(pb))
        if (abs(pb) > pi/2.):
            pb -= pi
        if (xa > xlimi[0] * 1.01) & (xa < xlimi[1]/1.01) & (ya > ylimi[0] * 1.01) & (ya < ylimi[1]/1.01) & ((ya <= yb) or not ((xb > xlimi[0] * 1.01) & (xb < xlimi[1]/1.01) & (yb > ylimi[0] * 1.01) & (yb < ylimi[1]/1.01))):
            ax.text(xa,ya,'$n = $' + str(nj),va = 'center',ha = 'center',color = 'Magenta',size = 6,zorder = 1,rotation = pa * 180./pi,bbox = dict(boxstyle = 'round,pad=0.1,rounding_size=0.1',fc = 'w',ec = 'None',alpha = 0.5))
            label_done = True
        elif (xb > xlimi[0] * 1.01) & (xb < xlimi[1]/1.01) & (yb > ylimi[0] * 1.01) & (yb < ylimi[1]/1.01):
            ax.text(xb,yb,'$n = $' + str(nj),va = 'center',ha = 'center',color = 'Magenta',size = 6,zorder = 1,rotation = pb * 180./pi,bbox = dict(boxstyle = 'round,pad=0.1,rounding_size=0.1',fc = 'w',ec = 'None',alpha = 0.5))
            label_done = True
        if label_done: break
    # --- End added for lopez24 model plotting ---

    #~~~~ Plot Shock Models ~~~~#
    if shock_models_loaded:
        xlines_available = all([any([x in shockgrid for x in xnumlab]), any([x in shockgrid for x in xdenlab])])
        ylines_available = all([any([y in shockgrid for y in ynumlab]), any([y in shockgrid for y in ydenlab])])
        
        if xlines_available and ylines_available:
            try:
                xgrid_shock = log10(sum([10.**shockgrid.get(x, zeros_like(shockgrid['v_shock'])) for x in xnumlab],axis = 0)) - \
                                log10(sum([10.**shockgrid.get(x, ones_like(shockgrid['v_shock'])) for x in xdenlab],axis = 0))
                ygrid_shock = log10(sum([10.**shockgrid.get(y, zeros_like(shockgrid['v_shock'])) for y in ynumlab],axis = 0)) - \
                                log10(sum([10.**shockgrid.get(y, ones_like(shockgrid['v_shock'])) for y in ydenlab],axis = 0))
                
                # Shock velocities and densities to plot
                vshock_to_plot = [80, 100, 120, 140, 160, 180, 200]
                nshock_to_plot = [1.0, 2.0, 3.0, 4.0]
                
                vshock_actual = []
                iv = []
                for vs in vshock_to_plot:
                    idx_vs = where(abs(shockgrid['v_shock'] - vs) < 1.0)[0]
                    if len(idx_vs) > 0:
                        iv.append(idx_vs[0])
                        vshock_actual.append(vs)
                
                jn_shock = []
                n_actual = []
                for ns in nshock_to_plot:
                    idx_ns = where(abs(shockgrid['n'] - ns) < 0.01)[0]
                    if len(idx_ns) > 0:
                        jn_shock.append(idx_ns[0])
                        n_actual.append(ns)
                
                # Robust fallbacks if preferred values not found
                if not iv:
                    iv = [0, len(shockgrid['v_shock'])//2, len(shockgrid['v_shock'])-1]
                    vshock_actual = [shockgrid['v_shock'][i] for i in iv]
                if not jn_shock:
                    jn_shock = [0, len(shockgrid['n'])//2, len(shockgrid['n'])-1]
                    n_actual = [shockgrid['n'][j] for j in jn_shock]

                if len(iv) > 0:
                    [ax.plot(10**xgrid_shock[ii,:],10**ygrid_shock[ii,:],color = 'Gray',zorder = 0,alpha = 0.2,
                            label = 'Shock' if ii == iv[0] else '') for ii in iv]
                    [ax.plot(10**xgrid_shock[:,jj],10**ygrid_shock[:,jj],ls = '--',color = 'Gray',zorder = 0,alpha = 0.2) 
                        for jj in jn_shock]
                    
                    # Add labels for shock velocities
                    label_done = False
                    for ii,vi in zip(iv,vshock_actual):
                        xci, yci = [xgrid_shock[ii,jj] for jj in jn_shock], [ygrid_shock[ii,jj] for jj in jn_shock]
                        
                        if len(xci) > 1:
                            pa = arctan2(yci[0] - yci[1], xci[0] - xci[1])
                            xa, ya = 10.**(xci[0] + dx * cos(pa)), 10.**(yci[0] + dy * sin(pa))
                            if (abs(pa) > pi/2.):
                                pa -= pi
                            
                            pb = arctan2(yci[-1] - yci[-2],xci[-1] - xci[-2])
                            xb, yb = 10.**(xci[-1] + dx * cos(pb)), 10.**(yci[-1] + dy * sin(pb))
                            if (abs(pb) > pi/2.):
                                pb -= pi
                            
                            if (xa > xlimi[0] * 1.01) & (xa < xlimi[1]/1.01) & (ya > ylimi[0] * 1.01) & (ya < ylimi[1]/1.01) & ((ya <= yb) or not ((xb > xlimi[0] * 1.01) & (xb < xlimi[1]/1.01) & (yb > ylimi[0] * 1.01) & (yb < ylimi[1]/1.01))):
                                ax.text(xa,ya,'$v_{sh} = $' + str(int(vi)),va = 'center',ha = 'center',
                                        color = 'Gray',size = 6,zorder = 1,rotation = pa * 180./pi,
                                        bbox = dict(boxstyle = 'round,pad=0.1,rounding_size=0.1',fc = 'w',ec = 'None',alpha = 0.5))
                                label_done = True
                            elif (xb > xlimi[0] * 1.01) & (xb < xlimi[1]/1.01) & (yb > ylimi[0] * 1.01) & (yb < ylimi[1]/1.01):
                                ax.text(xb,yb,'$v_{sh} = $' + str(int(vi)),va = 'center',ha = 'center',
                                        color = 'Gray',size = 6,zorder = 1,rotation = pb * 180./pi,
                                        bbox = dict(boxstyle = 'round,pad=0.1,rounding_size=0.1',fc = 'w',ec = 'None',alpha = 0.5))
                                label_done = True
                        if label_done: break
                    
                    # Add labels for densities
                    label_done = False
                    for jj,nj in zip(jn_shock,n_actual):
                        xci, yci = [xgrid_shock[ii,jj] for ii in iv], [ygrid_shock[ii,jj] for ii in iv]
                        
                        if len(xci) > 1:
                            pa = arctan2(yci[0] - yci[1],xci[0] - xci[1])
                            xa, ya = 10.**(xci[0] + dx * cos(pa)), 10.**(yci[0] + dy * sin(pa))
                            if (abs(pa) > pi/2.):
                                pa -= pi

                            pb = arctan2(yci[-1] - yci[-2],xci[-1] - xci[-2])
                            xb, yb = 10.**(xci[-1] + dx * cos(pb)), 10.**(yci[-1] + dy * sin(pb))
                            if (abs(pb) > pi/2.):
                                pb -= pi
                            
                            if (xa > xlimi[0] * 1.01) & (xa < xlimi[1]/1.01) & (ya > ylimi[0] * 1.01) & (ya < ylimi[1]/1.01) & ((ya <= yb) or not ((xb > xlimi[0] * 1.01) & (xb < xlimi[1]/1.01) & (yb > ylimi[0] * 1.01) & (yb < ylimi[1]/1.01))):
                                ax.text(xa,ya,'$n = $' + str(nj),va = 'center',ha = 'center',
                                        color = 'Gray',size = 6,zorder = 1,rotation = pa * 180./pi,
                                        bbox = dict(boxstyle = 'round,pad=0.1,rounding_size=0.1',fc = 'w',ec = 'None',alpha = 0.5))
                                label_done = True
                            elif (xb > xlimi[0] * 1.01) & (xb < xlimi[1]/1.01) & (yb > ylimi[0] * 1.01) & (yb < ylimi[1]/1.01):
                                ax.text(xb,yb,'$n = $' + str(nj),va = 'center',ha = 'center',
                                        color = 'Gray',size = 6,zorder = 1,rotation = pb * 180./pi,
                                        bbox = dict(boxstyle = 'round,pad=0.1,rounding_size=0.1',fc = 'w',ec = 'None',alpha = 0.5))
                                label_done = True
                        if label_done: break
                
            except Exception as e:
                print(f"  Could not plot shock models for diagram {idx+1}: {e}")


    # --- End shock model plotting ---

    # Add labels for log U and log n directions
    ax.annotate('', xy=(0.05, 0.95), xytext=(0.05, 0.85),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
                xycoords='axes fraction')
    ax.text(0.06, 0.9, 'log $U$', transform=ax.transAxes, rotation=90, va='center', fontsize=10)

    ax.annotate('', xy=(0.05, 0.95), xytext=(0.15, 0.95),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
                xycoords='axes fraction')
    ax.text(0.1, 0.96, 'log $n$', transform=ax.transAxes, ha='center', fontsize=10)

    # Add an 'if' condition to call legend ONLY for one subplot
    if idx == 3:
        leg = ax.legend(numpoints = 1,handlelength = 1.2,loc = legi,fontsize = 11)
        leg.get_frame().set_alpha(0.0)
        leg.get_frame().set_linewidth(0)
        
    xlab = r'$' + '+'.join(['[' + x[0].upper() + x[1:x.index('_') - 1] + rm.toRoman(int(x[x.index('_') - 1])) + x[x.index('_'):].replace('_',']_{') + '}' for x in xnumlab]) + '/' + '+'.join(['[' + x[0].upper() + x[1:x.index('_') - 1] + rm.toRoman(int(x[x.index('_') - 1])) + x[x.index('_'):].replace('_',']_{') + '}' for x in xdenlab]) + '$'
    ylab = r'$' + '+'.join(['[' + y[0].upper() + y[1:y.index('_') - 1] + rm.toRoman(int(y[y.index('_') - 1])) + y[y.index('_'):].replace('_',']_{') + '}' for y in ynumlab]) + '/' + '+'.join(['[' + y[0].upper() + y[1:y.index('_') - 1] + rm.toRoman(int(y[y.index('_') - 1])) + y[y.index('_'):].replace('_',']_{') + '}' for y in ydenlab]) + '$'

    ax.set_xlim(xlimi)
    ax.set_ylim(ylimi)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)

# Save the combined 2x2 grid plot
fig_grid.tight_layout()
fig_grid.savefig('./figs/all_other_ratios_grid.pdf')
close(fig_grid)