using LinearAlgebra,TensorOperations,LinearMaps,Arpack

function apply_2local_H(v::AbstractVector,H_local::Matrix)
    D = length(v)
    N = Int(round(log2(D)))
    Hv = zero(v)
    for i in 1:N
        v = reshape(v,(4,div(D,4)))
        Hv = reshape(Hv,(4,div(D,4)))
        Hv += H_local*v
        v = reshape(v,(2,div(D,2)))
        v = transpose(v)
        Hv = reshape(Hv,(2,div(D,2)))
        Hv = transpose(Hv)
    end
    Hv = reshape(Hv,D)
    return Hv
end

function get_Ising_eigenstates(N::Int,h::Float64 = 1.0)
    ## Get the first three eigenstates of critical Ising model with PBC on N spins 
    sigmaX = [[0.0 1.0];[1.0 0.0]]
    sigmaZ = [[1.0 0.0];[0.0 -1.0]]
    Id = [[1.0 0.0];[0.0 1.0]]
    @tensor H_ising[a,b,c,d] := -sigmaX[a,c] * sigmaX[b,d] - h * sigmaZ[a,c] * Id[b,d]
    H_ising = reshape(H_ising,(4,4));
    f = LinearMap{Float64}(x->apply_2local_H(x,H_ising)-2*N*x, 2^N, issymmetric = true);
    Es, psis = Arpack.eigs(f,nev=3,which=:LM);
    Es = (2*N).+Es
    return Es,psis
end



################## MPO to dense and generic ground state ########################

function mpo_to_matrix(mpo::MPO_open{T}) where T
    ### This transforms the local MPO to a local Hamiltonian in matrix form
    if isempty(mpo)
        throw(ArgumentError("MPO cannot be empty"))
    end
    
    N = length(mpo)
    
    if N == 1
        # Single site: contract trivial bonds
        tensor = mpo[1]
        # tensor has shape (1, ket, 1, bra) for open boundaries
        @tensor result[k, b] := tensor[dd, k, dd, b]
        return result
        
    elseif N == 2
        # Two sites
        @tensor result[k1, k2, b1, b2] := mpo[1][dd, k1, α, b1] * mpo[2][α, k2, dd, b2]
        D1,D2,D3,D4 = size(result)
        result = reshape(result,(D1*D2,D3*D4))
        return result
        
    elseif N == 3
        # Three sites
        @tensor result[k1, k2, k3, b1, b2, b3] := mpo[1][dd, k1, α, b1] * mpo[2][α, k2, β, b2] * mpo[3][β, k3, dd, b3]
        D1,D2,D3,D4,D5,D6 = size(result)
        result = reshape(result,(D1*D2*D3,D4*D5*D6))
        return result
        
    else
        throw(ArgumentError("MPO length greater than 3"))
    end
end


function apply_2local_H_optimized(v::AbstractVector, H_local::Matrix)
    D = length(v)
    N = Int(round(log2(D)))
    D_half = div(D,2)
    
    # Pre-allocate temporary arrays
    Hv = zero(v)
    v_temp = similar(v)
    Hv_temp = similar(Hv)
    
    for i in 1:N
        # Reshape to (4, D/4) for matrix multiplication
        v_reshaped = reshape(v, (4, div(D, 4)))
        Hv_reshaped = reshape(Hv, (4, div(D, 4)))
        
        # In-place matrix multiplication
        mul!(Hv_reshaped, H_local, v_reshaped, 1.0, 1.0)
        
        @views begin
            v_temp_matrix = reshape(v_temp, (2, D_half))
            Hv_temp_matrix = reshape(Hv_temp, (2, D_half))
            
            v_temp_matrix[1, :] .= v[1:D_half]       
            v_temp_matrix[2, :] .= v[D_half+1:end]   
            Hv_temp_matrix[1, :] .= Hv[1:D_half]
            Hv_temp_matrix[2, :] .= Hv[D_half+1:end]
        end
        
        # Swap references
        v, v_temp = v_temp, v
        Hv, Hv_temp = Hv_temp, Hv
    end
    
    return Hv
end

function apply_translation_optimized(v::AbstractArray)
    D = length(v)
    D_half = div(D,2)
    v_temp = similar(v)
    @views begin
        v_temp_matrix = reshape(v_temp, (2, D_half))
            
        v_temp_matrix[1, :] .= v[1:D_half]       
        v_temp_matrix[2, :] .= v[D_half+1:end]   
    end
    return v_temp
end

function shift_wave_vector(k::Float64;Nmax = 24)
    ## k -> k + integer such that k in [-1/2 + 1/Nmax , 1/2]
    k0 = Int(floor(k))
    ki = k - k0
    if ki > 1/2 + 1/(2*Nmax)
        ki = ki - 1
    end
    return ki
end

function get_Ising_eigenstates_optimized(N::Int,h::Float64 = 1.0;nev = 12, Eshift = 2.0)
    ## Get the first 12 eigenstates of critical Ising model with PBC on N spins 
    ## Make sure that Eshift*N is sufficient to get the low energy part to have the largest absolute value
    sigmaX = [[0.0 1.0];[1.0 0.0]]
    sigmaZ = [[1.0 0.0];[0.0 -1.0]]
    Id = [[1.0 0.0];[0.0 1.0]]
    @tensor H_ising[a,b,c,d] := -sigmaX[a,c] * sigmaX[b,d] - h * sigmaZ[a,c] * Id[b,d]
    H_ising = reshape(H_ising,(4,4));
    f = LinearMap{Float64}(x->apply_translation_optimized(apply_2local_H_optimized(x,H_ising)-Eshift*N*x), 2^N, ishermitian = false);
    Es, psis = Arpack.eigs(f,nev=nev,which=:LM); ## exp(i*momentum) * (energy-2N) 
    Ps = angle.(Es) .+ pi;
    ens = -abs.(Es) .+ Eshift*N;
    ks = shift_wave_vector.(Ps./(2pi)).*N
    return ens, ks, psis
end

function get_XXZ_eigenstates_optimized(N::Int,Jz::Float64 = 0.0;nev = 12, Eshift = 2.0)
    ## Get the first three eigenstates of AFM XXZ model with PBC on N spins 
    ## definition H = - XX - YY + Jz*ZZ
    sigmaX = [[0.0 1.0];[1.0 0.0]]
    sigmaZ = [[1.0 0.0];[0.0 -1.0]]
    sigmaY = im*sigmaZ*sigmaX
    Id = [[1.0 0.0];[0.0 1.0]]
    @tensor H_XXZ[a,b,c,d] := - sigmaX[a,c] * sigmaX[b,d] - sigmaY[a,c] * sigmaY[b,d] + Jz * sigmaZ[a,c] * sigmaZ[b,d]
    H_XXZ = reshape(H_XXZ,(4,4));
    f = LinearMap{Float64}(x->apply_translation_optimized(apply_2local_H_optimized(x,H_XXZ)-Eshift*N*x), 2^N, ishermitian = false);
    Es, psis = Arpack.eigs(f,nev=nev,which=:LM); ## exp(i*momentum) * (energy-2N) 
    Ps = angle.(Es) .+ pi;
    ens = -abs.(Es) .+ Eshift*N;
    ks = shift_wave_vector.(Ps./(2pi)).*N
    return ens, ks, psis
end